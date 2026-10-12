"""The superstep body and the `lax.scan` drivers (design.md §5).

Two jitted entry points: `advance` runs the loop and keeps nothing but the state (warm-up);
`record` runs it with monitors writing into preallocated outputs. Both are built from the same
superstep body, so a warm-up is the same arithmetic as a recorded run.
"""

from functools import partial

import jax
import jax.numpy as jnp
from jax import lax

from hwbs.connectivity import history
from hwbs.monitors import temporal
from hwbs.monitors.base import MonitorState
from hwbs.network.plan import NetworkPlan, Params, RunPlan, SubnetPlan
from hwbs.runtime import prologue
from hwbs.runtime.kernel import step_subnetwork
from hwbs.runtime.prologue import Offsets
from hwbs.runtime.state import SimState, SubnetState
from hwbs.typing import Array

Outputs = dict[str, tuple[Array, ...]]


def _superstep(
    plan: NetworkPlan,
    params: Params,
    offsets: Offsets,
    state: SimState,
    i: Array,
    outputs: Outputs | None,
) -> tuple[SimState, Outputs | None]:
    """Advance by one superstep of `plan.superstep` base ticks; `i` counts supersteps."""
    subnets = state.subnets
    for p in range(plan.superstep):
        # The firing set of each tick is static, so this is straight-line code. Every
        # subnetwork firing on the tick reads the same incoming state, which is what makes the
        # result independent of declaration order.
        tick = state.n + p
        incoming = subnets
        updated = {}
        for sp in plan.subnets:
            if p % sp.ticks:
                continue
            x, y, key = step_subnetwork(plan, sp, params, offsets, incoming, tick, p)
            previous = incoming[sp.name]
            # Absolute index of the sample just produced, on the subnetwork's own grid, and its
            # index within the recorded run.
            sample = tick // sp.ticks + 1
            k = i * (plan.superstep // sp.ticks) + p // sp.ticks
            buffer = previous.history
            derived = previous.derived
            if buffer is not None:
                buffer = history.write(buffer, sample, y)
                # What the connections read -- reduced by pi_src, averaged for the `mean`
                # bridge -- derived once per step here rather than per pair at the read
                # (design.md §4.4, §4.8).
                derived = tuple(
                    history.write(
                        d, sample, history.derive(buffer, sample, dp.window, dp.selection)
                    )
                    for dp, d in zip(sp.derived, derived, strict=True)
                )
            outs = None if outputs is None else outputs[sp.name]
            monitors, outs = _feed_monitors(sp, previous.monitors, outs, sample, k, y)
            if outputs is not None:
                assert outs is not None
                outputs = {**outputs, sp.name: outs}
            updated[sp.name] = SubnetState(
                x=x, history=buffer, derived=derived, monitors=monitors, key=key
            )
        subnets = {**incoming, **updated}
    return SimState(subnets=subnets, n=state.n + plan.superstep), outputs


def _feed_monitors(
    sp: SubnetPlan,
    states: tuple[MonitorState, ...],
    outs: tuple[Array, ...] | None,
    sample: Array,
    k: Array,
    y: Array,
) -> tuple[tuple[MonitorState, ...], tuple[Array, ...] | None]:
    new_states = []
    new_outs = []
    for m, mp in enumerate(sp.monitors):
        state, out = temporal.feed(mp, states[m], None if outs is None else outs[m], sample, k, y)
        new_states.append(state)
        if out is not None:
            new_outs.append(out)
    return tuple(new_states), None if outs is None else tuple(new_outs)


@partial(jax.jit, static_argnames=("plan", "n_supersteps"))
def advance(plan: NetworkPlan, n_supersteps: int, params: Params, state: SimState) -> SimState:
    """Run `n_supersteps` supersteps and return the final state; no monitor output."""
    offsets = prologue.offsets(plan, params)

    def body(carry: SimState, i: Array) -> tuple[SimState, None]:
        carry, _ = _superstep(plan, params, offsets, carry, i, None)
        return carry, None

    final, _ = lax.scan(body, state, jnp.arange(n_supersteps))
    return final


@partial(jax.jit, static_argnames=("plan", "run"))
def record(
    plan: NetworkPlan, run: RunPlan, params: Params, state: SimState
) -> tuple[SimState, Outputs]:
    """Run `run.n_supersteps` supersteps, recording every monitor."""
    offsets = prologue.offsets(plan, params)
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
        state, recorded = _superstep(plan, params, offsets, state, i, outputs)
        assert recorded is not None
        return (state, recorded), None

    (final, outputs), _ = lax.scan(body, (state, outputs), jnp.arange(run.n_supersteps))
    finished = {
        sp.name: tuple(
            temporal.finish(mp, out) for mp, out in zip(sp.monitors, outputs[sp.name], strict=True)
        )
        for sp in plan.subnets
    }
    return final, finished
