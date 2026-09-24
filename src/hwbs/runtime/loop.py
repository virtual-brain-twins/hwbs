"""The superstep body and the `lax.scan` drivers (design.md §5).

Two jitted entry points: `advance` runs the loop and keeps nothing but the state (warm-up);
`record` runs it with monitors writing into preallocated outputs. Both are built from the same
superstep body, so a warm-up is the same arithmetic as a recorded run.
"""

from functools import partial

import jax
import jax.numpy as jnp
from jax import lax

from hwbs.monitors.temporal import record_sample
from hwbs.network.plan import NetworkPlan, Params, RunPlan, SubnetPlan
from hwbs.runtime.kernel import step_subnetwork
from hwbs.runtime.state import SimState, SubnetState
from hwbs.typing import Array

Outputs = dict[str, tuple[Array, ...]]


def _superstep(
    plan: NetworkPlan, params: Params, state: SimState, i: Array, outputs: Outputs | None
) -> tuple[SimState, Outputs | None]:
    """Advance by one superstep of `plan.superstep` base ticks; `i` counts supersteps."""
    subnets = state.subnets
    for p in range(plan.superstep):
        # The firing set of each tick is static, so this is straight-line code. Every
        # subnetwork firing on the tick reads the same incoming state, which is what makes the
        # result independent of declaration order.
        incoming = subnets
        updated = {}
        for sp in plan.subnets:
            if p % sp.ticks:
                continue
            theta = params.subnets[sp.name].theta
            x, y = step_subnetwork(sp, theta, incoming[sp.name].x)
            updated[sp.name] = SubnetState(x=x)
            if outputs is not None:
                # Index of this step within the run, on the subnetwork's own grid.
                k = i * (plan.superstep // sp.ticks) + p // sp.ticks
                outputs = {**outputs, sp.name: _feed_monitors(sp, outputs[sp.name], k, y)}
        subnets = {**incoming, **updated}
    return SimState(subnets=subnets, n=state.n + plan.superstep), outputs


def _feed_monitors(
    sp: SubnetPlan, outs: tuple[Array, ...], k: Array, y: Array
) -> tuple[Array, ...]:
    return tuple(
        record_sample(mp.selection, out, k, y) for mp, out in zip(sp.monitors, outs, strict=True)
    )


@partial(jax.jit, static_argnames=("plan", "n_supersteps"))
def advance(plan: NetworkPlan, n_supersteps: int, params: Params, state: SimState) -> SimState:
    """Run `n_supersteps` supersteps and return the final state; no monitor output."""

    def body(carry: SimState, i: Array) -> tuple[SimState, None]:
        carry, _ = _superstep(plan, params, carry, i, None)
        return carry, None

    final, _ = lax.scan(body, state, jnp.arange(n_supersteps))
    return final


@partial(jax.jit, static_argnames=("plan", "run"))
def record(
    plan: NetworkPlan, run: RunPlan, params: Params, state: SimState
) -> tuple[SimState, Outputs]:
    """Run `run.n_supersteps` supersteps, recording every monitor."""
    # Preallocated and carried rather than stacked as scan outputs: in general a monitor emits
    # a varying number of samples per superstep (design.md §4.6).
    outputs: Outputs = {
        sp.name: tuple(
            jnp.zeros((n, sp.size, mp.selection.n_channels), dtype=state.subnets[sp.name].x.dtype)
            for mp, n in zip(sp.monitors, n_samples, strict=True)
        )
        for sp, n_samples in zip(plan.subnets, run.n_samples, strict=True)
    }

    def body(carry: tuple[SimState, Outputs], i: Array) -> tuple[tuple[SimState, Outputs], None]:
        state, outputs = carry
        state, recorded = _superstep(plan, params, state, i, outputs)
        assert recorded is not None
        return (state, recorded), None

    (final, outputs), _ = lax.scan(body, (state, outputs), jnp.arange(run.n_supersteps))
    return final, outputs
