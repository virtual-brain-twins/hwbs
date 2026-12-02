"""The superstep body and the `lax.scan` drivers.

Two jitted entry points: `advance` runs the loop and keeps nothing but the state (warm-up);
`record` runs it with monitors writing into preallocated outputs. Both are built from the same
superstep body, so a warm-up is the same arithmetic as a recorded run. Each is static only in its
own length, so changing the warm-up alone never recompiles the recording.

Monitor outputs ride in the carry and are written on the steps that complete a window, rather
than stacked as scan outputs. A monitor's `dt` need not divide the superstep, so the number of
samples per superstep is not constant, and there is nothing of fixed shape to stack.

The supersteps run in blocks of `plan.noise_block`, each drawing the noise of all its steps at
once -- state noise, input noise and the normals of a probabilistic F. The
noise of a step depends on its key and its index alone, so neither the block size nor where a
run ends changes any result.
"""

from functools import partial

import jax
import jax.numpy as jnp
from jax import lax

from hwbs import noise
from hwbs.connectivity import history
from hwbs.monitors import temporal
from hwbs.monitors.base import MonitorState
from hwbs.network.plan import NetworkPlan, Params, RunPlan, SubnetPlan
from hwbs.runtime import prologue
from hwbs.runtime.kernel import step_subnetwork
from hwbs.runtime.prologue import Offsets
from hwbs.runtime.state import SimState, SubnetState
from hwbs.typing import Array, Key

Outputs = dict[str, tuple[Array, ...]]
# The keys of each drawing subnetwork's consumers: state noise, input noise, a probabilistic F.
Streams = dict[str, tuple[Key | None, Key | None, Key | None]]
# The standard normals drawn ahead, per subnetwork that draws: for each, an array over
# (firings, n_nodes, d_x) for state noise, one over (firings, n_nodes, d_I) for input noise and one
# over (firings, n_nodes, n_eps) for the model, None where absent, behind any leading axis over
# supersteps.
type Normals = tuple[Array | None, Array | None, Array | None]
Draws = dict[str, Normals]
type Carry = tuple[SimState, Outputs | None]


def _streams(plan: NetworkPlan, state: SimState) -> Streams:
    streams = {}
    for sp in plan.subnets:
        key = state.subnets[sp.name].key
        if key is not None:
            streams[sp.name] = noise.consumer_keys(
                key, sp.state_noise, sp.input_noise, sp.stochastic
            )
    return streams


def _draw(plan: NetworkPlan, streams: Streams, state: SimState, length: int) -> Draws:
    """The noise of the next `length` supersteps, over (superstep, firing, ...).

    Step `j` of a subnetwork -- the step from its sample `j` to `j + 1` -- draws with
    `step_key(k, j)`, `j` counted on the subnetwork's own grid since the initial condition.
    """
    draws = {}
    for sp in plan.subnets:
        if sp.name not in streams:
            continue
        k_state, k_input, k_model = streams[sp.name]
        shape = (length, plan.superstep // sp.ticks, sp.size)
        j0 = state.n // sp.ticks
        dtype = state.subnets[sp.name].x.dtype
        draws[sp.name] = (
            _block(k_state, j0, (*shape, sp.n_state), dtype),
            _block(k_input, j0, (*shape, sp.n_inputs), dtype),
            _block(k_model, j0, (*shape, sp.n_eps), dtype),
        )
    return draws


def _block(key: Key | None, j0: Array, shape: tuple[int, ...], dtype: jnp.dtype) -> Array | None:
    """Normals over `shape` = (supersteps, firings, n_nodes, width), steps from `j0` on."""
    if key is None:
        return None
    count = shape[0] * shape[1]
    return noise.normals(key, j0, count, shape[2:], dtype).reshape(shape)


def _superstep(
    plan: NetworkPlan,
    params: Params,
    offsets: Offsets,
    streams: Streams,
    state: SimState,
    i: Array,
    draws: Draws,
    outputs: Outputs | None,
) -> tuple[SimState, Outputs | None]:
    """Advance by one superstep of `plan.superstep` base ticks; `i` counts supersteps, and
    `draws` holds this superstep's noise."""
    subnets = state.subnets
    # Only stimuli read the simulation clock; a network without any never computes it.
    stimulated = any(sp.stimuli for sp in plan.subnets)
    for p in range(plan.superstep):
        # The firing set of each tick is static, so this is straight-line code. Every
        # subnetwork firing on the tick reads the same incoming state, which is what makes the
        # result independent of declaration order.
        tick = state.n + p
        clock = tick - state.origin if stimulated else None
        incoming = subnets
        updated = {}
        for sp in plan.subnets:
            if p % sp.ticks:
                continue
            q = p // sp.ticks  # which firing of the superstep this is
            eta_state, eta_input, eps = (
                None if eta is None else eta[q] for eta in draws.get(sp.name, (None, None, None))
            )
            x, y = step_subnetwork(
                plan, sp, params, offsets, incoming, tick, clock, p, eta_state, eta_input, eps
            )
            previous = incoming[sp.name]
            # Absolute index of the sample just produced, on the subnetwork's own grid, and its
            # index within the recorded run.
            sample = tick // sp.ticks + 1
            k = i * (plan.superstep // sp.ticks) + q
            buffer = previous.history
            derived = previous.derived
            if buffer is not None:
                buffer = history.write(buffer, sample, y)
                # What the connections read -- reduced by pi_src, averaged for the `mean`
                # bridge -- derived once per step here rather than per pair at the read.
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
                x=x, history=buffer, derived=derived, monitors=monitors, key=previous.key
            )
        subnets = {**incoming, **updated}
    return SimState(subnets=subnets, n=state.n + plan.superstep, origin=state.origin), outputs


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


def _run(plan: NetworkPlan, params: Params, carry: Carry, n_supersteps: int) -> Carry:
    """Run `n_supersteps` supersteps from `carry`: whole blocks in a scan, then the remainder
    as one shorter block. Both lengths are static."""
    offsets = prologue.offsets(plan, params)
    streams = _streams(plan, carry[0])

    def superstep(carry: Carry, xs: tuple[Array, Draws]) -> tuple[Carry, None]:
        state, outputs = carry
        i, draws = xs
        return _superstep(plan, params, offsets, streams, state, i, draws, outputs), None

    def run_block(carry: Carry, i0: Array, length: int) -> Carry:
        draws = _draw(plan, streams, carry[0], length)
        if length == 1:
            return superstep(carry, (i0, jax.tree.map(lambda eta: eta[0], draws)))[0]
        return lax.scan(superstep, carry, (i0 + jnp.arange(length), draws))[0]

    block = plan.noise_block
    n_blocks, tail = divmod(n_supersteps, block)
    if n_blocks:
        carry, _ = lax.scan(
            lambda c, b: (run_block(c, b * block, block), None), carry, jnp.arange(n_blocks)
        )
    if tail:
        carry = run_block(carry, jnp.asarray(n_blocks * block), tail)
    return carry


@partial(jax.jit, static_argnames=("plan", "n_supersteps"))
def advance(plan: NetworkPlan, n_supersteps: int, params: Params, state: SimState) -> SimState:
    """Run `n_supersteps` supersteps and return the final state; no monitor output."""
    final, _ = _run(plan, params, (state, None), n_supersteps)
    return final


@partial(jax.jit, static_argnames=("plan", "run"))
def record(
    plan: NetworkPlan, run: RunPlan, params: Params, state: SimState
) -> tuple[SimState, Outputs]:
    """Run `run.n_supersteps` supersteps, recording every monitor."""
    # Preallocated and carried rather than stacked as scan outputs: in general a monitor emits
    # a varying number of samples per superstep.
    outputs: Outputs = {
        sp.name: tuple(
            jnp.zeros((n, sp.size, mp.selection.n_channels), dtype=state.subnets[sp.name].x.dtype)
            for mp, n in zip(sp.monitors, n_samples, strict=True)
        )
        for sp, n_samples in zip(plan.subnets, run.n_samples, strict=True)
    }
    final, recorded = _run(plan, params, (state, outputs), run.n_supersteps)
    assert recorded is not None
    finished = {
        sp.name: tuple(
            temporal.finish(mp, out) for mp, out in zip(sp.monitors, recorded[sp.name], strict=True)
        )
        for sp in plan.subnets
    }
    return final, finished
