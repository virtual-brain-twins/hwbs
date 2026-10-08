"""`simulate(parameters=...)`: the configured Params with some leaves replaced (design.md §2).

The overrides are given in user units, under the names the spec uses -- `parameters`,
`state_noise` and `input_noise` of a subnetwork by name, and `weights`, `delays`, `lengths` and
`velocity` of a connection by the handle `connect()` returned -- and are converted here into
the `Params` the runtime takes. Everything not named keeps its configured value.

The conversion is written on the leaves with `jnp`, so a leaf may be a tracer: this is the route
by which `grad`, `vmap` and `jit` reach the parameters. What only a concrete value allows -- the
bounds, finiteness, the parameter ranges -- is checked when the value is concrete and skipped
when it is traced, which is when the declared bounds are the only protection (design.md §4.4).
"""

from collections.abc import Mapping, Sequence
from dataclasses import replace
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np

from hwbs import noise
from hwbs.connectivity import delays
from hwbs.connectivity.connection import Connection
from hwbs.errors import ConfigurationError, PortError
from hwbs.models.params import warn_out_of_range
from hwbs.network.plan import ConnectionParams, NetworkPlan, Params, SubnetParams
from hwbs.network.subnetwork import Subnetwork
from hwbs.runtime.state import float_dtype
from hwbs.typing import Array, ArrayLike

SUBNETWORK_KEYS = ("parameters", "state_noise", "input_noise")
CONNECTION_KEYS = ("weights", "delays", "lengths", "velocity")


def override(
    net: NetworkPlan,
    params: Params,
    subnets: Sequence[Subnetwork],
    connections: Sequence[Connection],
    parameters: Mapping[Any, Any],
) -> Params:
    """`params` with the leaves `parameters` names replaced.

    `connections` are the network's connections in the order of `params.connections`.
    """
    if not isinstance(parameters, Mapping):
        raise ConfigurationError(
            "parameters= must be a dict keyed by subnetwork name or connection, "
            f"got {type(parameters).__name__}"
        )
    by_name = {s.name: s for s in subnets}
    subnet_params = dict(params.subnets)
    connection_params = list(params.connections)
    for key, value in parameters.items():
        if isinstance(key, str):
            if key not in by_name:
                raise ConfigurationError(
                    f"parameters= names unknown subnetwork '{key}'; the network has {list(by_name)}"
                )
            plan = net.subnet(key)
            subnet_params[key] = _subnetwork(
                by_name[key], plan.state_noise, plan.input_noise, subnet_params[key], value
            )
        elif isinstance(key, Connection):
            k = next((k for k, c in enumerate(connections) if c is key), None)
            if k is None:
                raise ConfigurationError(f"parameters= names {key.label}, not part of this network")
            mode = net.connections[k].delays
            connection_params[k] = _connection(key, mode, net, connection_params[k], value)
        else:
            raise TypeError(
                "parameters= is keyed by subnetwork name or by the connection connect() "
                f"returned, got {key!r}"
            )
    return Params(subnets=subnet_params, connections=tuple(connection_params))


def _subnetwork(
    s: Subnetwork,
    state_noise: bool,
    input_noise: bool,
    current: SubnetParams,
    value: object,
) -> SubnetParams:
    where = f"parameters['{s.name}']"
    entries = _entries(value, SUBNETWORK_KEYS, where)
    model = s.model
    theta = dict(current.theta)
    sigma = current.sigma
    sigma_in = current.sigma_in

    given = entries.get("parameters", {})
    unknown = sorted(set(_mapping(given, f"{where}['parameters']")) - set(model.param_spec))
    if unknown:
        raise ConfigurationError(
            f"{where}['parameters']: unknown parameter(s) {unknown}; the model has "
            f"{sorted(model.param_spec)}"
        )
    concrete = {}
    for name, v in given.items():
        theta[name] = _per_node(v, s.size, f"{where}['parameters']['{name}']")
        if (array := _concrete(v)) is not None:
            concrete[name] = np.broadcast_to(array, (s.size,))
    warn_out_of_range(model.param_spec, concrete, f"subnetwork '{s.name}', parameters=")

    for name, v in _mapping(entries.get("state_noise", {}), f"{where}['state_noise']").items():
        here = f"{where}['state_noise']['{name}']"
        if not state_noise:
            raise ConfigurationError(
                f"{here}: the subnetwork has no state noise. Whether it draws is fixed by "
                "set_state_noise(); parameters= changes amplitudes only"
            )
        assert sigma is not None
        column = model.state_vars.index(noise.state_variable(model, name, here))
        sigma = sigma.at[:, column].set(_amplitude(v, s.size, here))

    for port, v in _mapping(entries.get("input_noise", {}), f"{where}['input_noise']").items():
        here = f"{where}['input_noise']['{port}']"
        if not input_noise:
            raise ConfigurationError(
                f"{here}: the subnetwork has no input noise. Whether it draws is fixed by "
                "set_input_noise(); parameters= changes amplitudes only"
            )
        if port not in model.input_ports:
            raise PortError(f"{here}: not among the input ports {list(model.input_ports)}")
        assert sigma_in is not None
        column = model.input_ports.index(port)
        sigma_in = sigma_in.at[:, column].set(_amplitude(v, s.size, here))

    return SubnetParams(theta=theta, sigma=sigma, sigma_in=sigma_in)


def _connection(
    c: Connection, mode: str, net: NetworkPlan, current: ConnectionParams, value: object
) -> ConnectionParams:
    where = f"parameters[{c.label}]"
    entries = _entries(value, CONNECTION_KEYS, where)
    shape = (c.target.size, c.source.size)
    result = current

    if "weights" in entries:
        weights = _matrix(entries["weights"], shape, f"{where}['weights']", nonnegative=False)
        result = replace(result, weights=weights)

    given = [name for name in ("delays", "lengths", "velocity") if name in entries]
    if not given:
        return result
    declared = {"delays": ("delays",), "lengths": ("lengths", "velocity")}.get(mode, ())
    if mode == "static":
        raise ConfigurationError(
            f"{where}: bridge '{c.bridge}' keeps its delays static, fixed at configure time "
            "where they are checked for causality, so they cannot be overridden"
        )
    wrong = [name for name in given if name not in declared]
    if wrong:
        spelled = " and ".join(f"{d}=" for d in declared) if declared else "no delays"
        raise ConfigurationError(
            f"{where}: {wrong} cannot be given; the connection was declared with {spelled}, "
            "and its history is sized for that"
        )

    longest = None
    if mode == "delays":
        ms = _matrix(entries["delays"], shape, f"{where}['delays']", nonnegative=True)
        if (array := _concrete(entries["delays"])) is not None:
            longest = float(np.max(array))
            ticks = jnp.asarray(delays.to_ticks(np.broadcast_to(array, shape), net.dt_base))
        else:
            ticks = delays.snap(ms * net.dt_base.denominator / net.dt_base.numerator)
        result = replace(result, delays=ticks.astype(float_dtype()))
    else:
        lengths = result.lengths
        velocity = result.velocity
        assert lengths is not None and velocity is not None
        if "lengths" in entries:
            lengths = _matrix(entries["lengths"], shape, f"{where}['lengths']", nonnegative=True)
        if "velocity" in entries:
            velocity = jnp.asarray(entries["velocity"], dtype=float_dtype())
            if velocity.shape != ():
                raise ConfigurationError(
                    f"{where}['velocity'] has shape {velocity.shape}; expected a scalar"
                )
            if (v := _concrete(velocity)) is not None and not (np.isfinite(v) and v > 0):
                raise ConfigurationError(f"{where}['velocity'] must be positive, got {float(v)}")
        concrete_lengths, concrete_velocity = _concrete(lengths), _concrete(velocity)
        if concrete_lengths is not None and concrete_velocity is not None:
            longest = float(np.max(concrete_lengths)) / float(concrete_velocity)
        result = replace(result, lengths=lengths, velocity=velocity)

    if longest is not None and longest > c.max_delay:
        raise ConfigurationError(
            f"{where}: gives delays up to {longest:g} ms, beyond max_delay = {c.max_delay:g} ms, "
            "which sized the history; declare max_delay= (or min_velocity=) on the connection "
            "to reach further"
        )
    return result


def _entries(value: object, allowed: tuple[str, ...], where: str) -> Mapping[str, Any]:
    entries = _mapping(value, where)
    unknown = sorted(str(k) for k in entries if k not in allowed)
    if unknown:
        raise ConfigurationError(
            f"{where}: unknown entries {unknown}; expected some of {list(allowed)}"
        )
    return entries


def _mapping(value: object, where: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise ConfigurationError(f"{where} must be a dict, got {type(value).__name__}")
    return value


def _concrete(value: ArrayLike) -> np.ndarray | None:
    """`value` as a float64 array, or None while it is being traced."""
    try:
        return np.asarray(value, dtype=np.float64)
    except jax.errors.TracerArrayConversionError:
        return None


def _per_node(value: ArrayLike, size: int, where: str) -> Array:
    """A scalar or `(size,)` value as `(size,)`, as `Subnetwork(parameters=...)` takes it."""
    array = jnp.asarray(value, dtype=float_dtype())
    if array.ndim == 0:
        return jnp.broadcast_to(array, (size,))
    if array.shape != (size,):
        raise ConfigurationError(f"{where} has shape {array.shape}; expected a scalar or ({size},)")
    return array


def _amplitude(value: ArrayLike, size: int, where: str) -> Array:
    array = _per_node(value, size, where)
    if (v := _concrete(value)) is not None and not (np.all(np.isfinite(v)) and np.all(v >= 0)):
        raise ConfigurationError(f"{where}: sigma must be finite and non-negative")
    return array


def _matrix(value: ArrayLike, shape: tuple[int, int], where: str, *, nonnegative: bool) -> Array:
    array = jnp.asarray(value, dtype=float_dtype())
    if array.shape != shape:
        raise ConfigurationError(
            f"{where} has shape {array.shape}; expected (n_tgt, n_src) = {shape}"
        )
    if (v := _concrete(value)) is not None:
        if not np.all(np.isfinite(v)):
            raise ConfigurationError(f"{where} must be finite")
        if nonnegative and np.any(v < 0):
            raise ConfigurationError(f"{where} must be non-negative")
    return array
