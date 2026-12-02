"""One subnetwork step: steps 1-5 of the loop in docs/developer.md."""

from collections.abc import Mapping

import jax.numpy as jnp

from hwbs import ports, timegrid
from hwbs.connectivity import history, select
from hwbs.network.plan import NetworkPlan, Params, SubnetPlan
from hwbs.runtime.prologue import Offsets
from hwbs.runtime.state import SubnetState
from hwbs.stimuli import series
from hwbs.typing import Array, Theta


def step_subnetwork(
    plan: NetworkPlan,
    sp: SubnetPlan,
    params: Params,
    offsets: Offsets,
    incoming: Mapping[str, SubnetState],
    tick: Array,
    clock: Array | None,
    phase: int,
    eta_state: Array | None,
    eta_input: Array | None,
    eps: Array | None,
) -> tuple[Array, Array]:
    """x_k -> (x_{k+1}, y_{k+1}) for every node of one subnetwork, firing at `tick`.

    `incoming` is the state every subnetwork firing on this tick reads; `clock` is the tick on
    the simulation clock, `tick - origin`, which only stimuli read (None in a network without
    any); `phase` is the tick's static position within the superstep. `eta_state`, `eta_input`
    and `eps` are the step's standard normals for state noise, input noise and a probabilistic
    F, drawn ahead by the loop; each is None where its consumer is absent.
    """
    subnet = params.subnets[sp.name]
    theta = subnet.theta
    x = incoming[sp.name].x

    u = _input(plan, sp, params, offsets, incoming, tick, clock, phase, x, theta)
    if eta_input is not None:
        # Outside h_post, per step, and not scaled by sqrt(dt) (modeling.md).
        assert subnet.sigma_in is not None
        u = u + subnet.sigma_in * eta_input

    dt = float(sp.dt)
    if sp.discrete:
        x_next = sp.stepper(
            lambda x, theta, u: sp.dynamics.step(x, theta, u, eps),
            x,
            theta,
            lambda s: u,
            dt,
            subnet.sigma,
            eta_state,
        )
    else:
        x_next = sp.stepper(sp.dynamics.dfun, x, theta, lambda s: u, dt, subnet.sigma, eta_state)
    return x_next, sp.dynamics.observe(x_next, theta)


def _input(
    plan: NetworkPlan,
    sp: SubnetPlan,
    params: Params,
    offsets: Offsets,
    incoming: Mapping[str, SubnetState],
    tick: Array,
    clock: Array | None,
    phase: int,
    x: Array,
    theta: Theta,
) -> Array:
    """The input u of every node: couplings summed per port, then the stimuli, then h_post.
    Computed once per step, at its left endpoint, and held across the stepper's stages."""
    columns: list[Array | None] = [None] * sp.n_inputs
    y_now = None
    for c in sp.incoming:
        cp = plan.connections[c]
        weights = params.connections[c].weights
        cols = params.connections[c].cols
        m_src = plan.subnet(cp.source).ticks
        buffer = incoming[cp.source].derived[cp.buffer]

        # Dense or sparse, one gather over (n_tgt, K) and a sum over K.
        newest = history.newest_sample(tick, m_src)
        read = offsets[c][phase % m_src]
        src = history.gather(buffer, newest, read.offsets, cols)
        if read.weight is not None:
            assert read.upper is not None
            upper = history.gather(buffer, newest, read.upper, cols)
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

    t = None
    for st, sparams in zip(sp.stimuli, params.subnets[sp.name].stimuli, strict=True):
        assert clock is not None
        if st.series is not None:
            assert sparams.values is not None
            course = series.read(st.series, sparams.values, clock)
        else:
            assert st.course is not None
            if t is None:
                t = timegrid.tick_time(clock, plan.dt_base, x.dtype)
            course = st.course(t, sparams.theta)
        # After the couplings, so that a stimulus adds as a coupling declared last would.
        contribution = sparams.weights * course
        column = columns[st.port]
        columns[st.port] = contribution if column is None else column + contribution
    return ports.inputs(columns, sp.posts, x)
