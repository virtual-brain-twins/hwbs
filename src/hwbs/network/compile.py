"""Spec -> Plan + Params. Host-side, run by `configure()`."""

from collections.abc import Sequence
from dataclasses import dataclass
from fractions import Fraction

import jax
import jax.numpy as jnp
import numpy as np

from hwbs import timegrid
from hwbs.connectivity import delays
from hwbs.connectivity.connection import Connection
from hwbs.errors import ConfigurationError
from hwbs.integrate import STEPPERS
from hwbs.models.base import ContinuousModel
from hwbs.models.params import warn_out_of_range
from hwbs.monitors import select
from hwbs.monitors.temporal import resolve_timing
from hwbs.network.plan import (
    ConnectionParams,
    ConnectionPlan,
    MonitorPlan,
    NetworkPlan,
    Params,
    Plan,
    RunPlan,
    SubnetParams,
    SubnetPlan,
)
from hwbs.network.subnetwork import Subnetwork
from hwbs.ports import PostFn
from hwbs.runtime.state import float_dtype
from hwbs.typing import Array, Theta, Time


@dataclass(frozen=True)
class NodeBatched:
    """A model's single-node functions, vmapped over the leading node axis.

    Batching is applied here rather than in the model so that model code stays unbatched and
    the batching strategy stays replaceable. Equality, and so the plan's hash, is the model's
    identity.
    """

    model: ContinuousModel

    def dfun(self, x: Array, theta: Theta, u: Array) -> Array:
        return jax.vmap(self.model.dfun)(x, theta, u)

    def observe(self, x: Array, theta: Theta) -> Array:
        return jax.vmap(self.model.observe)(x, theta)


def compile_network(
    subnets: Sequence[Subnetwork], connected: Sequence[Connection] = ()
) -> tuple[NetworkPlan, Params]:
    """The structural plan and the parameters of a network: everything but the run length.

    `connected` are the connections declared through `Network.connect`; those declared through
    a subnetwork are harvested from it.
    """
    names = [s.name for s in subnets]
    duplicates = sorted({n for n in names if names.count(n) > 1})
    if duplicates:
        raise ConfigurationError(f"subnetwork names must be unique; repeated: {duplicates}")

    dt_base = timegrid.base_tick(s._dt for s in subnets)
    ticks = {
        s.name: timegrid.as_multiple(
            s._dt, dt_base, f"dt of subnetwork '{s.name}'", "the smallest dt in the network"
        )
        for s in subnets
    }
    superstep = timegrid.lcm(ticks.values())
    if superstep > 1:
        rates = ", ".join(f"'{s.name}' at {timegrid.format_ms(s._dt)}" for s in subnets)
        raise NotImplementedError(
            f"subnetworks stepping at different rates are not supported yet ({rates})"
        )

    # Each target sums its incoming connections in this order: its own intra-connections, then
    # those of the network. Neither depends on the order the subnetworks are listed in, so
    # neither does the floating-point sum (design.md §6, order independence).
    connections = [c for s in subnets for c in s._connections] + list(connected)
    horizons = dict.fromkeys(names, 0)
    connection_plans = []
    connection_params = []
    for c in connections:
        plan, params = _compile_connection(c, dt_base)
        connection_plans.append(plan)
        connection_params.append(params)
        # The history a source keeps is sized by the longest delay anything reads it with.
        longest = float(delays.to_ticks(np.asarray(c.max_delay), dt_base))
        needed = delays.horizon(longest, ticks[c.source.name])
        horizons[c.source.name] = max(horizons[c.source.name], needed)

    plans = []
    params = {}
    for s in subnets:
        where = f"subnetwork '{s.name}'"
        _check_model_shapes(s.model, where)
        warn_out_of_range(s.model.param_spec, s.parameters, where)
        incoming = tuple(k for k, c in enumerate(connections) if c.target is s)
        plans.append(
            SubnetPlan(
                name=s.name,
                size=s.size,
                dt=s._dt,
                ticks=ticks[s.name],
                dynamics=NodeBatched(s.model),
                stepper=STEPPERS[s.method],
                monitors=tuple(_monitor_plan(s, k) for k in range(s.n_monitors)),
                posts=_posts(s, [connections[k] for k in incoming]),
                incoming=incoming,
                horizon=horizons[s.name],
                noisy=bool(s.state_noise),
            )
        )
        theta = {name: jnp.asarray(v, dtype=float_dtype()) for name, v in s.parameters.items()}
        params[s.name] = SubnetParams(theta=theta, sigma=_sigma(s))

    net = NetworkPlan(dt_base, superstep, tuple(plans), tuple(connection_plans))
    return net, Params(subnets=params, connections=tuple(connection_params))


def complete(net: NetworkPlan, T: Time, warmup: Time | None) -> Plan:
    """Fix the two scan lengths and the output sizes."""
    run = timegrid.as_time(T, "T")
    warm = timegrid.as_time(0 if warmup is None else warmup, "warmup", allow_zero=True)
    superstep = "the superstep (the least common multiple of the subnetwork dt)"
    n_run = timegrid.as_multiple(run, net.superstep_ms, "T", superstep)
    n_warmup = timegrid.as_multiple(warm, net.superstep_ms, "warmup", superstep)
    n_samples = tuple(
        tuple(
            timegrid.as_multiple(run, mp.dt, "T", f"dt of monitor {k} of subnetwork '{sp.name}'")
            for k, mp in enumerate(sp.monitors)
        )
        for sp in net.subnets
    )
    return Plan(network=net, run=RunPlan(n_run, n_samples), n_warmup=n_warmup)


def _compile_connection(
    c: Connection, dt_base: Fraction
) -> tuple[ConnectionPlan, ConnectionParams]:
    if c.bridge is None and c.source._dt != c.target._dt:
        raise ConfigurationError(
            f"{c.label}: the source and target step at different rates, so bridge= is required"
        )
    dtype = float_dtype()
    delay_ticks = lengths = velocity = None
    if c.delays is not None:
        mode = "delays"
        delay_ticks = jnp.asarray(delays.to_ticks(c.delays, dt_base), dtype=dtype)
    elif c.lengths is not None:
        mode = "lengths"
        lengths = jnp.asarray(c.lengths, dtype=dtype)
        velocity = jnp.asarray(c.velocity, dtype=dtype)
    else:
        mode = "none"

    _check_coupling(c, dtype)
    plan = ConnectionPlan(
        label=c.label,
        source=c.source.name,
        target=c.target.name,
        selection=c.selection,
        port=c.target.model.input_ports.index(c.target_port),
        reference=c.reference,
        coupling=c.coupling,
        bridge="floor" if c.bridge is None else c.bridge,
        delays=mode,
    )
    params = ConnectionParams(
        weights=jnp.asarray(c.weights, dtype=dtype),
        delays=delay_ticks,
        lengths=lengths,
        velocity=velocity,
    )
    return plan, params


def _sigma(s: Subnetwork) -> Array | None:
    """The diagonal of Sigma, one column per state variable, zero where none is set."""
    if not s.state_noise:
        return None
    columns = [s.state_noise.get(var, np.zeros(s.size)) for var in s.model.state_vars]
    return jnp.asarray(np.stack(columns, axis=-1), dtype=float_dtype())


def _posts(s: Subnetwork, incoming: Sequence[Connection]) -> tuple[PostFn | None, ...]:
    """h_post per input port, checked: only a port something couples into may transform its
    input, since the runtime applies post unconditionally and h_post(0) would be injected."""
    connected = {c.target_port for c in incoming}
    for port, post in s.posts.items():
        if post is None:
            continue
        where = f"subnetwork '{s.name}', port '{port}'"
        if port not in connected:
            raise ConfigurationError(
                f"{where}: a post-synaptic transformation is set, but no coupling targets the "
                "port; an unconnected port must keep the identity"
            )
        column = jax.ShapeDtypeStruct((s.size,), float_dtype())
        out = jax.eval_shape(post, column)
        if getattr(out, "shape", None) != column.shape:
            raise ConfigurationError(
                f"{where}: the post-synaptic transformation returns shape "
                f"{getattr(out, 'shape', None)} for an input of shape {column.shape}; it must "
                "act elementwise"
            )
    return tuple(s.posts.get(port) for port in s.model.input_ports)


def _check_coupling(c: Connection, dtype: np.dtype) -> None:
    shape = (c.target.size, c.source.size)
    src = jax.ShapeDtypeStruct(shape, dtype)
    tgt = jax.ShapeDtypeStruct((shape[0], 1), dtype) if c.coupling.needs_target else None
    out = jax.eval_shape(c.coupling.pre, src, tgt)
    if getattr(out, "shape", None) != shape:
        raise ConfigurationError(
            f"{c.label}: {type(c.coupling).__name__}.pre returns shape "
            f"{getattr(out, 'shape', None)} for sources of shape {shape}; it must act "
            "elementwise"
        )


def _monitor_plan(s: Subnetwork, k: int) -> MonitorPlan:
    monitor = s.monitors[k]
    where = f"monitor {k} of subnetwork '{s.name}'"
    selection = select.resolve(monitor.ports, monitor.reduce_ports, s.model.output_ports, where)
    dt, n_dt, n_window, n_ahead = resolve_timing(monitor, s._dt, where)
    return MonitorPlan(selection, dt, n_dt, n_window, n_ahead, s._dt)


def _check_model_shapes(model: ContinuousModel, where: str) -> None:
    """Trace the single-node functions abstractly, so a shape bug is reported by name here
    rather than as a broadcasting error deep inside the scan."""
    dtype = float_dtype()
    x = jax.ShapeDtypeStruct((len(model.state_vars),), dtype)
    u = jax.ShapeDtypeStruct((len(model.input_ports),), dtype)
    theta = {name: jax.ShapeDtypeStruct((), dtype) for name in model.param_spec}
    label = f"{where}: {type(model).__name__}"

    dx = jax.eval_shape(model.dfun, x, theta, u)
    if dx.shape != x.shape:
        raise ConfigurationError(
            f"{label}.dfun returns shape {dx.shape} for one node; expected {x.shape}, one "
            "entry per state variable"
        )
    y = jax.eval_shape(model.observe, x, theta)
    expected = (len(model.output_ports),)
    if y.shape != expected:
        raise ConfigurationError(
            f"{label}.observe returns shape {y.shape} for one node; expected {expected}, one "
            "entry per output port"
        )
