"""SimState and initial conditions."""

from collections.abc import Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal

import jax
import jax.numpy as jnp
import numpy as np

from hwbs import noise
from hwbs.connectivity import history
from hwbs.errors import ConfigurationError
from hwbs.monitors import temporal
from hwbs.monitors.base import MonitorState
from hwbs.typing import Array, ArrayLike, Key

if TYPE_CHECKING:
    from hwbs.network.plan import NetworkPlan, Params, SubnetPlan

type InitSpec = ArrayLike | Mapping[str, ArrayLike] | Literal["zeros"]
"""The initial state of one subnetwork: an `(n_nodes, n_state)` array, a dict
`{state_var: scalar or (n_nodes,)}`, or `'zeros'`."""


@jax.tree_util.register_dataclass
@dataclass(frozen=True)
class SubnetState:
    x: Array  # (n_nodes, d_x)
    # Observables of the last `horizon` samples, sample s in slot s mod horizon; None when no
    # connection reads this subnetwork.
    history: Array | None  # (horizon, n_nodes, d_y)
    # The buffers connections read, derived from the history, one per SubnetPlan.derived and
    # addressed the same way, sample s in slot s mod its own horizon.
    derived: tuple[Array, ...]  # (horizon, n_nodes)
    # Per monitor, its ring of newest samples and the state of its transform, if any.
    monitors: tuple[MonitorState, ...]
    # The subnetwork's PRNG key, None for one that does not draw. It stays as it is over a run:
    # the noise of a step derives from it and the step's index, which is what
    # makes chained runs and warm-up continue the stream.
    key: Key | None


@jax.tree_util.register_dataclass
@dataclass(frozen=True)
class SimState:
    """Everything a run carries forward, and all that is needed to continue it: the state and
    the history of every subnetwork, the noise streams, the monitors and the simulation clock.

    A run's `Result.final_state`, to pass back as `simulate(state=...)`. It is a JAX pytree;
    its fields are internal.
    """

    subnets: dict[str, SubnetState]  # by subnetwork name, so declaration order is irrelevant
    n: Array  # tick counter, in base ticks since the initial condition
    # The tick at t = 0 of the simulation clock: the end of the warm-up of the run begun from
    # the initial condition. Stimuli read `n - origin`; a continued run carries it, so the
    # clock runs on across chained runs as the noise does.
    origin: Array


def float_dtype() -> np.dtype:
    """The floating dtype states and parameters are held in: JAX's default."""
    return np.dtype(jax.dtypes.canonicalize_dtype(np.float64))


def tick_dtype() -> np.dtype:
    return np.dtype(jax.dtypes.canonicalize_dtype(np.int64))


def initial_state(
    net: "NetworkPlan",
    params: "Params",
    init: Mapping[str, InitSpec],
    history: Mapping[str, ArrayLike] | None = None,
    key: Key | int | None = None,
    origin: int = 0,
) -> SimState:
    """Build the state at the initial condition from per-subnetwork initial conditions, given by
    name. `origin` is the warm-up in base ticks: the clock reads `-origin` here.

    The past is derived unless given: the system is taken to have rested at the initial state,
    so the history holds its observable, repeated. `history` replaces that for the subnetworks
    it names (see `explicit_history`). The monitor rings always start from the repeated initial
    observable. Each subnetwork that draws gets its key from the root `key`.
    """
    if not isinstance(init, Mapping):
        raise ConfigurationError(
            "init= must be a dict {subnetwork name: initial condition}, "
            f"got {type(init).__name__}"
        )
    names = [sp.name for sp in net.subnets]
    unknown = sorted(set(init) - set(names))
    if unknown:
        raise ConfigurationError(f"init= names unknown subnetwork(s) {unknown}")
    missing = [name for name in names if name not in init]
    if missing:
        raise ConfigurationError(f"init= gives no initial condition for {missing}")

    given = _check_history_names(net, history)
    keys = noise.initial_keys(noise.root_key(key), names)
    subnets = {}
    for sp in net.subnets:
        x = _initial_x(sp, init[sp.name])
        y = sp.dynamics.observe(x, params.subnets[sp.name].theta)
        if sp.name in given:
            past = explicit_history(sp, given[sp.name])
        else:
            past = jnp.broadcast_to(y, (sp.horizon, *y.shape)) if sp.horizon else None
        monitors = tuple(temporal.initial_state(mp, y) for mp in sp.monitors)
        subnets[sp.name] = SubnetState(
            x=x,
            history=past,
            derived=initial_derived(sp, past),
            monitors=monitors,
            key=keys[sp.name] if sp.noisy else None,
        )
    return SimState(
        subnets=subnets,
        n=jnp.zeros((), dtype=tick_dtype()),
        origin=jnp.asarray(origin, dtype=tick_dtype()),
    )


def initial_derived(sp: "SubnetPlan", past: Array | None) -> tuple[Array, ...]:
    """The derived buffers at t = 0, derived from the past the history holds exactly as the
    loop derives them later -- which is what the history's extra `n_w` entries are for."""
    derived = []
    for dp in sp.derived:
        assert past is not None, f"subnetwork '{sp.name}' keeps derived buffers but no history"
        samples = jnp.arange(1 - dp.horizon, 1)
        values = history.derive(past, samples, dp.window, dp.selection)
        derived.append(values[jnp.argsort(samples % dp.horizon)])
    return tuple(derived)


def _check_history_names(
    net: "NetworkPlan", history: Mapping[str, ArrayLike] | None
) -> Mapping[str, ArrayLike]:
    if history is None:
        return {}
    if not isinstance(history, Mapping):
        raise ConfigurationError(
            f"history= must be a dict {{subnetwork name: array}}, got {type(history).__name__}"
        )
    names = [sp.name for sp in net.subnets]
    unknown = sorted(set(history) - set(names))
    if unknown:
        raise ConfigurationError(f"history= names unknown subnetwork(s) {unknown}")
    unread = sorted(sp.name for sp in net.subnets if sp.name in history and not sp.horizon)
    if unread:
        raise ConfigurationError(
            f"history= is given for {unread}, but no connection reads from them, so they "
            "keep no history"
        )
    return history


def explicit_history(sp: "SubnetPlan", past: ArrayLike) -> Array:
    """A user-given past, `(horizon, n_nodes, d_y)` in time order, as the ring buffer at t = 0.

    Entry `-1` is the sample at t = 0, entry `-1 - k` the one at `t = -k Delta`; it is what a
    read at that time sees, so the last entry is normally the initial observable. The buffer
    addresses sample `s` by slot `s mod horizon`, so the array is permuted into that order.
    """
    shape = (sp.horizon, sp.size, sp.n_outputs)
    value = np.asarray(past, dtype=np.float64)
    if value.shape != shape:
        raise ConfigurationError(
            f"history['{sp.name}'] has shape {value.shape}; expected (horizon, n_nodes, n_output) "
            f"= {shape}, output ports {list(sp.dynamics.model.output_ports)}"
        )
    if not np.all(np.isfinite(value)):
        raise ConfigurationError(f"history['{sp.name}'] must be finite")
    slots = np.arange(sp.horizon)
    # Slot j holds sample -k with j = -k mod horizon, i.e. k = -j mod horizon.
    return jnp.asarray(value[sp.horizon - 1 - (-slots) % sp.horizon], dtype=float_dtype())


def _initial_x(sp: "SubnetPlan", spec: InitSpec) -> Array:
    where = f"init['{sp.name}']"
    state_vars = sp.dynamics.model.state_vars
    shape = (sp.size, sp.n_state)

    if isinstance(spec, str):
        if spec != "zeros":
            raise ConfigurationError(f"{where}: the only named initial condition is 'zeros'")
        return jnp.zeros(shape, dtype=float_dtype())

    if isinstance(spec, Mapping):
        unknown = sorted(set(spec) - set(state_vars))
        missing = [v for v in state_vars if v not in spec]
        if unknown or missing:
            raise ConfigurationError(
                f"{where}: must give each of the state variables {list(state_vars)}"
                + (f"; unknown {unknown}" if unknown else "")
                + (f"; missing {missing}" if missing else "")
            )
        # jnp rather than np throughout, so that an initial condition may be traced.
        columns = []
        for var in state_vars:
            value = jnp.asarray(spec[var], dtype=float_dtype())
            if value.ndim == 0:
                value = jnp.full(sp.size, value)
            elif value.shape != (sp.size,):
                raise ConfigurationError(
                    f"{where}['{var}'] has shape {value.shape}; expected a scalar or ({sp.size},)"
                )
            columns.append(value)
        return jnp.stack(columns, axis=-1)

    value = jnp.asarray(spec, dtype=float_dtype())
    if value.shape != shape:
        raise ConfigurationError(
            f"{where} has shape {value.shape}; expected (n_nodes, n_state) = {shape}, "
            f"state variables {list(state_vars)}"
        )
    return value


def check_state(net: "NetworkPlan", state: SimState) -> SimState:
    """Check a state passed back in with `state=` against the plan it is to continue under."""
    if not isinstance(state, SimState):
        raise ConfigurationError(
            f"state= must be the final_state of an earlier result, got {type(state).__name__}"
        )
    names = sorted(sp.name for sp in net.subnets)
    if sorted(state.subnets) != names:
        raise ConfigurationError(
            f"state= holds subnetworks {sorted(state.subnets)}, but the network has {names}"
        )
    subnets = {}
    for sp in net.subnets:
        sub = state.subnets[sp.name]
        where = f"subnetwork '{sp.name}'"
        x = _checked(sub.x, (sp.size, sp.n_state), f"a state for {where}")
        assert x is not None
        past = None
        if sp.horizon:
            shape = (sp.horizon, sp.size, sp.n_outputs)
            past = _checked(sub.history, shape, f"a history for {where}")
        elif sub.history is not None:
            _checked(sub.history, None, f"a history for {where}")
        if len(sub.derived) != len(sp.derived):
            raise ConfigurationError(
                f"state= holds {len(sub.derived)} derived buffer(s) for {where}, which keeps "
                f"{len(sp.derived)}. Was it produced by this network, configured as it is now?"
            )
        derived = []
        for dp, d in zip(sp.derived, sub.derived, strict=True):
            buffer = _checked(d, (dp.horizon, sp.size), f"a derived buffer for {where}")
            assert buffer is not None
            derived.append(buffer)
        if len(sub.monitors) != len(sp.monitors):
            raise ConfigurationError(
                f"state= holds {len(sub.monitors)} monitor state(s) for {where}, which has "
                f"{len(sp.monitors)} monitor(s)"
            )
        monitors = []
        for k, (mp, held) in enumerate(zip(sp.monitors, sub.monitors, strict=True)):
            what = f"monitor {k} of {where}"
            if not isinstance(held, MonitorState):
                raise ConfigurationError(f"state= holds no monitor state for {what}")
            channels = (sp.size, mp.selection.n_channels)
            ring = None if mp.accumulates else (mp.n_window, *channels)
            transform = None
            if mp.transform is not None:
                transform = mp.transform.rest(channels, float_dtype()).shape
            monitors.append(
                MonitorState(
                    ring=_checked(held.ring, ring, f"a ring for {what}"),
                    transform=_checked(held.transform, transform, f"a transform state for {what}"),
                )
            )
        subnets[sp.name] = SubnetState(
            x=x,
            history=past,
            derived=tuple(derived),
            monitors=tuple(monitors),
            key=_checked_key(sp, sub.key, where),
        )
    return SimState(
        subnets=subnets,
        n=jnp.asarray(state.n, dtype=tick_dtype()),
        origin=jnp.asarray(state.origin, dtype=tick_dtype()),
    )


def _checked_key(sp: "SubnetPlan", key: Key | None, where: str) -> Key | None:
    if sp.noisy and key is None:
        raise ConfigurationError(
            f"state= holds no PRNG key for {where}, which draws (noise or a stochastic model). "
            "Was it produced by this network, configured as it is now?"
        )
    if not sp.noisy and key is not None:
        raise ConfigurationError(
            f"state= holds a PRNG key for {where}, which draws nothing. Was it produced "
            "by this network, configured as it is now?"
        )
    if key is not None and not noise.is_key(key):
        raise ConfigurationError(f"state= holds something other than a PRNG key for {where}")
    return key


def _checked(value: Array | None, shape: tuple[int, ...] | None, what: str) -> Array | None:
    """`value` as a float array of `shape`, or None where `shape` is; else the error a state
    from a differently configured network earns."""
    got = None if value is None else tuple(value.shape)
    if got != shape:
        raise ConfigurationError(
            f"state= holds {what} of shape {got}; expected {shape}. Was it produced by this "
            "network, configured as it is now?"
        )
    return None if value is None else jnp.asarray(value, dtype=float_dtype())
