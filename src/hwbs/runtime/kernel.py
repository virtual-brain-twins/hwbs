"""One subnetwork step (design.md §5, steps 1-5)."""

from collections.abc import Mapping

import jax
import jax.numpy as jnp

from hwbs import ports
from hwbs.connectivity import history, select
from hwbs.network.plan import NetworkPlan, Params, SubnetPlan
from hwbs.runtime.prologue import Offsets
from hwbs.runtime.state import SubnetState
from hwbs.typing import Array, Key, Theta


def step_subnetwork(
    plan: NetworkPlan,
    sp: SubnetPlan,
    params: Params,
    offsets: Offsets,
    incoming: Mapping[str, SubnetState],
    tick: Array,
    phase: int,
) -> tuple[Array, Array, Key | None]:
    """x_k -> (x_{k+1}, y_{k+1}) for every node of one subnetwork, firing at `tick`, with the
    subnetwork's key advanced past what the step drew.

    `incoming` is the state every subnetwork firing on this tick reads; `phase` is the tick's
    static position within the superstep.
    """
    subnet = params.subnets[sp.name]
    theta = subnet.theta
    x = incoming[sp.name].x
    key = incoming[sp.name].key
    k_state = k_input = k_model = None
    if key is not None:
        # One split per step, into the carried key and one per consumer present, in a fixed
        # order; which are present is static, and so is the arity (design.md §4.5).
        consumers = (sp.state_noise, sp.input_noise, sp.stochastic)
        key, *drawn = jax.random.split(key, 1 + sum(consumers))
        k_state, k_input, k_model = (drawn.pop(0) if present else None for present in consumers)

    u = _input(plan, sp, params, offsets, incoming, tick, phase, x, theta)
    if k_input is not None:
        # Outside h_post, per step, and not scaled by sqrt(dt) (modeling.md).
        assert subnet.sigma_in is not None
        u = u + subnet.sigma_in * jax.random.normal(k_input, u.shape, u.dtype)

    dt = float(sp.dt)
    if sp.discrete:
        x_next = sp.stepper(
            lambda x, theta, u: sp.dynamics.step(x, theta, u, k_model),
            x,
            theta,
            lambda s: u,
            dt,
            subnet.sigma,
            k_state,
        )
    else:
        x_next = sp.stepper(sp.dynamics.dfun, x, theta, lambda s: u, dt, subnet.sigma, k_state)
    return x_next, sp.dynamics.observe(x_next, theta), key


def _input(
    plan: NetworkPlan,
    sp: SubnetPlan,
    params: Params,
    offsets: Offsets,
    incoming: Mapping[str, SubnetState],
    tick: Array,
    phase: int,
    x: Array,
    theta: Theta,
) -> Array:
    """The input u of every node: couplings summed per port, then h_post. Computed once per
    step and held across the stepper's stages."""
    columns: list[Array | None] = [None] * sp.n_inputs
    y_now = None
    for c in sp.incoming:
        cp = plan.connections[c]
        weights = params.connections[c].weights
        m_src = plan.subnet(cp.source).ticks
        source = incoming[cp.source]
        buffer = source.history if cp.mean is None else source.means[cp.mean]
        assert buffer is not None, f"{cp.label}: the source keeps no history"

        newest = history.newest_sample(tick, m_src)
        read = offsets[c][phase % m_src]
        src = history.gather(buffer, newest, read.offsets, cp.selection)
        if read.weight is not None:
            assert read.upper is not None
            upper = history.gather(buffer, newest, read.upper, cp.selection)
            src = src + read.weight * (upper - src)
        src = jnp.broadcast_to(src, weights.shape)
        tgt = None
        if cp.reference is not None:
            # The target's own current value needs no history: its incoming state is x(t).
            if y_now is None:
                y_now = sp.dynamics.observe(x, theta)
            tgt = select.apply(cp.reference, y_now)
        contribution = jnp.sum(weights * cp.coupling.pre(src, tgt), axis=-1)

        column = columns[cp.port]
        columns[cp.port] = contribution if column is None else column + contribution
    return ports.inputs(columns, sp.posts, x)
