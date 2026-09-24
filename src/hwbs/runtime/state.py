"""SimState and initial conditions (design.md §4.7)."""

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Literal

import jax
import jax.numpy as jnp
import numpy as np

from hwbs.errors import ConfigurationError
from hwbs.network.plan import NetworkPlan, SubnetPlan
from hwbs.typing import Array, ArrayLike

# An initial condition for one subnetwork: an (n_nodes, d_s) array, a dict
# {state_var: scalar or (n_nodes,)}, or 'zeros'.
type InitSpec = ArrayLike | Mapping[str, ArrayLike] | Literal["zeros"]


@jax.tree_util.register_dataclass
@dataclass(frozen=True)
class SubnetState:
    x: Array  # (n_nodes, d_s)


@jax.tree_util.register_dataclass
@dataclass(frozen=True)
class SimState:
    """Everything a run carries forward, and all that is needed to continue it."""

    subnets: dict[str, SubnetState]  # by subnetwork name, so declaration order is irrelevant
    n: Array  # tick counter, in base ticks since the initial condition


def float_dtype() -> np.dtype:
    """The floating dtype states and parameters are held in: JAX's default."""
    return np.dtype(jax.dtypes.canonicalize_dtype(np.float64))


def tick_dtype() -> np.dtype:
    return np.dtype(jax.dtypes.canonicalize_dtype(np.int64))


def initial_state(net: NetworkPlan, init: Mapping[str, InitSpec]) -> SimState:
    """Build the state at t = 0 from per-subnetwork initial conditions, given by name."""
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

    subnets = {sp.name: SubnetState(x=_initial_x(sp, init[sp.name])) for sp in net.subnets}
    return SimState(subnets=subnets, n=jnp.zeros((), dtype=tick_dtype()))


def _initial_x(sp: SubnetPlan, spec: InitSpec) -> Array:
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
        columns = []
        for var in state_vars:
            value = np.asarray(spec[var], dtype=np.float64)
            if value.ndim == 0:
                value = np.full(sp.size, value)
            elif value.shape != (sp.size,):
                raise ConfigurationError(
                    f"{where}['{var}'] has shape {value.shape}; expected a scalar or ({sp.size},)"
                )
            columns.append(value)
        return jnp.asarray(np.stack(columns, axis=-1), dtype=float_dtype())

    value = np.asarray(spec, dtype=np.float64)
    if value.shape != shape:
        raise ConfigurationError(
            f"{where} has shape {value.shape}; expected (n_nodes, n_state) = {shape}, "
            f"state variables {list(state_vars)}"
        )
    return jnp.asarray(value, dtype=float_dtype())


def check_state(net: NetworkPlan, state: SimState) -> SimState:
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
        x = state.subnets[sp.name].x
        if x.shape != (sp.size, sp.n_state):
            raise ConfigurationError(
                f"state= holds a state of shape {x.shape} for subnetwork '{sp.name}'; "
                f"expected {(sp.size, sp.n_state)}"
            )
        subnets[sp.name] = SubnetState(x=jnp.asarray(x, dtype=float_dtype()))
    return SimState(subnets=subnets, n=jnp.asarray(state.n, dtype=tick_dtype()))
