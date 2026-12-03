"""`simulate(parameters=...)`: the configured Params with some leaves replaced.

The overrides are given in user units, each under the name of what it overrides -- subnetworks,
connections and stimuli share one namespace -- and are converted here into the `Params` the
runtime takes: `parameters`, `state_noise` and `input_noise` of a subnetwork; `weights`,
`delays`, `lengths` and `velocity` of a connection; `weights`, the parameters and a series'
`values` of a stimulus. Everything not named keeps its configured value. The keys are strings
only, so the dict is a pytree JAX can flatten, and a whole `parameters=` can be batched.

A sparse connection takes its per-edge quantities edge by edge, `(nnz,)` in the canonical order
of `connectivity/sparse.py`; a scipy sparse `weights` replaces the pattern, on the host, within
the fan-in width the layout was compiled for.

The conversion is written on the leaves with `jnp`, so a leaf may be a tracer: this is the route
by which `grad`, `vmap` and `jit` reach the parameters. What only a concrete value allows -- the
bounds, finiteness, the parameter ranges -- is checked when the value is concrete and skipped
when it is traced, which is when the declared bounds are the only protection.
"""

from collections.abc import Mapping, Sequence
from dataclasses import replace
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import scipy.sparse
from jax.experimental.sparse import JAXSparse

from hwbs import noise
from hwbs.connectivity import delays, sparse
from hwbs.connectivity.connection import Connection
from hwbs.errors import ConfigurationError, PortError
from hwbs.models.params import warn_out_of_range
from hwbs.network.plan import (
    ConnectionParams,
    ConnectionPlan,
    NetworkPlan,
    Params,
    StimulusParams,
    SubnetParams,
)
from hwbs.network.subnetwork import Subnetwork
from hwbs.runtime.state import float_dtype
from hwbs.stimuli.base import Stimulus
from hwbs.stimuli.series import TimeSeries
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
            f"parameters= must be a dict keyed by name, got {type(parameters).__name__}"
        )
    # Unique across the three kinds, as configure() has checked.
    targets: dict[str, Subnetwork | tuple[int, Connection] | tuple[Subnetwork, int, Stimulus]]
    targets = {s.name: s for s in subnets}
    targets |= {c.name: (k, c) for k, c in enumerate(connections) if c.name is not None}
    targets |= {
        st.name: (s, k, st)
        for s in subnets
        for k, st in enumerate(s.stimuli)
        if st.name is not None
    }
    subnet_params = dict(params.subnets)
    connection_params = list(params.connections)
    for key, value in parameters.items():
        if not isinstance(key, str):
            raise TypeError(_not_a_name(key))
        target = targets.get(key)
        if target is None:
            raise ConfigurationError(
                f"parameters= names '{key}', which is not in the network; the names are "
                f"{list(targets)}. A connection or a stimulus is named with name="
            )
        if isinstance(target, Subnetwork):
            plan = net.subnet(key)
            subnet_params[key] = _subnetwork(
                target, plan.state_noise, plan.input_noise, subnet_params[key], value
            )
        elif len(target) == 2:
            k, c = target
            cp = net.connections[k]
            connection_params[k] = _connection(c, cp, net, connection_params[k], value)
        else:
            owner, k, st = target
            current = subnet_params[owner.name]
            stimuli = list(current.stimuli)
            stimuli[k] = _stimulus(st, owner, stimuli[k], value)
            subnet_params[owner.name] = replace(current, stimuli=tuple(stimuli))
    return Params(subnets=subnet_params, connections=tuple(connection_params))


def _not_a_name(key: object) -> str:
    if isinstance(key, Connection | Stimulus):
        what = "connection" if isinstance(key, Connection) else "stimulus"
        return (
            f"parameters= is keyed by name, not by the {what} object {key!r}; give it "
            "name= and use that"
        )
    return f"parameters= is keyed by name, of a subnetwork, connection or stimulus; got {key!r}"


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

    return replace(current, theta=theta, sigma=sigma, sigma_in=sigma_in)


def _stimulus(
    st: Stimulus, s: Subnetwork, current: StimulusParams, value: object
) -> StimulusParams:
    where = f"parameters['{st.name}']"
    allowed = ("weights", *st.param_spec, *(("values",) if isinstance(st, TimeSeries) else ()))
    entries = _entries(value, allowed, where)
    result = current
    if "weights" in entries:
        result = replace(
            result, weights=_per_node(entries["weights"], s.size, f"{where}['weights']")
        )
        _finite(entries["weights"], f"{where}['weights']")
    theta = dict(result.theta)
    for name in st.param_spec:
        if name in entries:
            here = f"{where}['{name}']"
            theta[name] = _per_node(entries[name], s.size, here)
            _finite(entries[name], here, unbounded=name in st.unbounded)
    result = replace(result, theta=theta)
    if "values" in entries:
        here = f"{where}['values']"
        assert current.values is not None
        values = jnp.asarray(entries["values"], dtype=float_dtype())
        if values.shape != current.values.shape:
            raise ConfigurationError(
                f"{here} has shape {values.shape}; expected {current.values.shape}, the shape "
                "the series was set with"
            )
        _finite(entries["values"], here)
        result = replace(result, values=values)
    return result


def _finite(value: object, where: str, unbounded: bool = False) -> None:
    if (v := _concrete(value)) is not None and not np.all(
        np.isfinite(v) | (unbounded & (v == np.inf))
    ):
        raise ConfigurationError(f"{where} must be finite")


def _connection(
    c: Connection, cp: ConnectionPlan, net: NetworkPlan, current: ConnectionParams, value: object
) -> ConnectionParams:
    where = f"parameters['{c.name}']"
    entries = _entries(value, CONNECTION_KEYS, where)
    shape = (c.target.size, c.source.size)
    result = current
    # The edges this run reads, and their layout: the configured ones unless `weights` gives a
    # new pattern, which then has every per-edge quantity read on it afresh.
    support = c.edges
    layout = None if c.edges is None else sparse.layout(c.edges, _width(cp))
    repatterned = False

    if "weights" in entries:
        here = f"{where}['weights']"
        given = entries["weights"]
        if support is not None and scipy.sparse.issparse(given):
            if cp.delays == "static":
                raise ConfigurationError(
                    f"{here}: bridge '{c.bridge}' keeps its delays static, laid out on the "
                    "configured edges, so the pattern cannot be replaced; give the values on "
                    "those edges instead"
                )
            support = sparse.canonical(given, shape, "weights", here, nonnegative=False)
            sparse.fits(support, _width(cp), c.label, here)
            layout = sparse.layout(support, _width(cp))
            repatterned = True
            weights = jnp.asarray(support.values, dtype=float_dtype())
            result = replace(result, cols=jnp.asarray(layout.cols))
        else:
            weights, _ = _pairs(
                given, "weights", shape, support, here, nonnegative=False, dense=False
            )
        result = replace(result, weights=_place(layout, weights))

    given = [name for name in ("delays", "lengths", "velocity") if name in entries]
    if not given and not repatterned:
        return result
    mode = cp.delays
    declared = {"delays": ("delays",), "lengths": ("lengths", "velocity")}.get(mode, ())
    if given and mode == "static":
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
        if "delays" in entries:
            ms, concrete = _pairs(
                entries["delays"], "delays", shape, support, f"{where}['delays']", nonnegative=True
            )
        else:
            concrete = c.on_support("delays", support, where)
            assert concrete is not None
            ms = jnp.asarray(concrete, dtype=float_dtype())
        if concrete is not None:
            longest = float(np.max(concrete, initial=0.0))
            ticks = jnp.asarray(delays.to_ticks(concrete, net.dt_base))
        else:
            ticks = delays.snap(ms * net.dt_base.denominator / net.dt_base.numerator)
        result = replace(result, delays=_place(layout, ticks.astype(float_dtype())))
    elif mode == "lengths":
        if "lengths" in entries:
            lengths, concrete_lengths = _pairs(
                entries["lengths"],
                "lengths",
                shape,
                support,
                f"{where}['lengths']",
                nonnegative=True,
            )
        else:
            concrete_lengths = c.on_support("lengths", support, where)
            assert concrete_lengths is not None
            lengths = jnp.asarray(concrete_lengths, dtype=float_dtype())
        velocity = result.velocity
        concrete_velocity: np.ndarray | None = np.asarray(c.velocity)
        if "velocity" in entries:
            velocity = jnp.asarray(entries["velocity"], dtype=float_dtype())
            if velocity.shape != ():
                raise ConfigurationError(
                    f"{where}['velocity'] has shape {velocity.shape}; expected a scalar"
                )
            concrete_velocity = _concrete(velocity)
            if concrete_velocity is not None and not (
                np.isfinite(concrete_velocity) and concrete_velocity > 0
            ):
                raise ConfigurationError(
                    f"{where}['velocity'] must be positive, got {float(concrete_velocity)}"
                )
        if concrete_lengths is not None and concrete_velocity is not None:
            longest = float(np.max(concrete_lengths, initial=0.0)) / float(concrete_velocity)
        result = replace(result, lengths=_place(layout, lengths), velocity=velocity)

    if longest is not None and longest > c.max_delay:
        raise ConfigurationError(
            f"{where}: gives delays up to {longest:g} ms, beyond max_delay = {c.max_delay:g} ms, "
            "which sized the history; declare max_delay= (or min_velocity=) on the connection "
            "to reach further"
        )
    return result


def _width(cp: ConnectionPlan) -> int:
    assert cp.fan_in is not None
    return cp.fan_in


def _place(layout: sparse.Layout | None, values: Array) -> Array:
    return values if layout is None else layout.place(values)


def _pairs(
    value: object,
    name: str,
    shape: tuple[int, int],
    support: sparse.Edges | None,
    where: str,
    *,
    nonnegative: bool,
    dense: bool = True,
) -> tuple[Array, np.ndarray | None]:
    """A per-pair override on the support the run reads, and its float64 value when concrete.

    Dense, an `(n_tgt, n_src)` matrix. Sparse, the values edge by edge in canonical order,
    `(nnz,)`; or, where `dense`, a matrix read on the edges -- a dense one, or a scipy sparse
    one storing every edge. A dense `weights` is not read on the edges: the entries off them
    would be dropped without a word, and nothing switches between the paths silently.
    """
    if isinstance(value, JAXSparse):
        raise NotImplementedError(
            f"{where}: a traced sparsity pattern is not supported yet; a pattern is replaced "
            "by a scipy sparse matrix, its values by an (nnz,) array"
        )
    if support is None:
        if scipy.sparse.issparse(value):
            raise ConfigurationError(
                f"{where} is sparse, but the connection was declared dense; whether it is "
                "sparse is fixed by the spec"
            )
        return _matrix(value, shape, where, nonnegative=nonnegative), _concrete(value)
    if scipy.sparse.issparse(value):
        assert dense, "a sparse weights= replaces the pattern"
        edges = sparse.canonical(value, shape, name, where, nonnegative=nonnegative)
        concrete = sparse.on_support(edges, support, name, where)
        return jnp.asarray(concrete, dtype=float_dtype()), concrete
    array = jnp.asarray(value, dtype=float_dtype())
    if array.shape == shape and dense:
        array = array[support.rows, support.cols]
        concrete = _concrete(value)
        if concrete is not None:
            concrete = concrete[support.rows, support.cols]
    elif array.shape == (support.nnz,):
        concrete = _concrete(value)
    else:
        spelled = f" or (n_tgt, n_src) = {shape} read on the edges" if dense else ""
        raise ConfigurationError(
            f"{where} has shape {array.shape}; the connection is sparse, so it takes "
            f"({support.nnz},), one value per edge in canonical order{spelled}"
        )
    if concrete is not None:
        _check_values(concrete, where, nonnegative=nonnegative)
    return array, concrete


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


def _concrete(value: object) -> np.ndarray | None:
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


def _matrix(value: object, shape: tuple[int, int], where: str, *, nonnegative: bool) -> Array:
    array = jnp.asarray(value, dtype=float_dtype())
    if array.shape != shape:
        raise ConfigurationError(
            f"{where} has shape {array.shape}; expected (n_tgt, n_src) = {shape}"
        )
    if (v := _concrete(value)) is not None:
        _check_values(v, where, nonnegative=nonnegative)
    return array


def _check_values(v: np.ndarray, where: str, *, nonnegative: bool) -> None:
    if not np.all(np.isfinite(v)):
        raise ConfigurationError(f"{where} must be finite")
    if nonnegative and np.any(v < 0):
        raise ConfigurationError(f"{where} must be non-negative")
