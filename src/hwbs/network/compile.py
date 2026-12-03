"""Spec -> Plan + Params. Host-side, run by `configure()`."""

import math
import warnings
from collections.abc import Sequence
from dataclasses import dataclass

import jax
import jax.numpy as jnp
import numpy as np

from hwbs import noise, timegrid
from hwbs.connectivity import bridge as bridges
from hwbs.connectivity import delays, sparse
from hwbs.connectivity.connection import Connection
from hwbs.connectivity.select import PortSelection
from hwbs.errors import ConfigurationError, PaddingWarning
from hwbs.integrate import STEPPERS, discrete
from hwbs.models.base import ContinuousModel, DiscreteModel
from hwbs.models.params import warn_out_of_range
from hwbs.monitors import select
from hwbs.monitors.temporal import resolve_timing
from hwbs.network.plan import (
    ConnectionParams,
    ConnectionPlan,
    DerivedPlan,
    MonitorPlan,
    NetworkPlan,
    Params,
    Plan,
    RunPlan,
    StaticArray,
    StimulusParams,
    StimulusPlan,
    SubnetParams,
    SubnetPlan,
)
from hwbs.network.schedule import Schedule, read_phases
from hwbs.network.schedule import build as build_schedule
from hwbs.network.subnetwork import Subnetwork
from hwbs.ports import PostFn
from hwbs.runtime.state import float_dtype
from hwbs.stimuli.base import Stimulus
from hwbs.stimuli.series import TimeSeries
from hwbs.typing import Array, Theta, Time


@dataclass(frozen=True)
class NodeBatched:
    """A model's single-node functions, vmapped over the leading node axis.

    Batching is applied here rather than in the model so that model code stays unbatched and
    the batching strategy stays replaceable. Equality, and so the plan's hash, is the model's
    identity.
    """

    model: ContinuousModel | DiscreteModel

    @property
    def discrete(self) -> bool:
        return isinstance(self.model, DiscreteModel)

    def dfun(self, x: Array, theta: Theta, u: Array) -> Array:
        assert isinstance(self.model, ContinuousModel)
        return jax.vmap(self.model.dfun)(x, theta, u)

    def step(self, x: Array, theta: Theta, u: Array, eps: Array | None) -> Array:
        """F for every node; a probabilistic F gets its node's row of `eps`."""
        model = self.model
        assert isinstance(model, DiscreteModel)
        if eps is None:
            return jax.vmap(lambda x, theta, u: model.step(x, theta, u, None))(x, theta, u)
        return jax.vmap(model.step)(x, theta, u, eps)

    def observe(self, x: Array, theta: Theta) -> Array:
        return jax.vmap(self.model.observe)(x, theta)


@dataclass(frozen=True)
class StimulusBatched:
    """A stimulus's time course for every node of its subnetwork, `(size,)`: a per-node one
    vmapped over the nodes' parameters, any other broadcast. Equality, and so the plan's hash,
    is the stimulus's identity."""

    stimulus: Stimulus
    size: int

    def __call__(self, t: Array, theta: Theta) -> Array:
        if self.stimulus.per_node:
            return jax.vmap(self.stimulus.value, in_axes=(None, 0))(t, theta)
        return jnp.broadcast_to(self.stimulus.value(t, theta), (self.size,))


def compile_network(
    subnets: Sequence[Subnetwork], connected: Sequence[Connection] = ()
) -> tuple[NetworkPlan, Params]:
    """The structural plan and the parameters of a network: everything but the run length.

    `connected` are the connections declared through `Network.connect`; those declared through
    a subnetwork are harvested from it.
    """
    names = [s.name for s in subnets]
    connections = ordered_connections(subnets, connected)
    _check_names(subnets, connections)

    schedule = build_schedule([(s.name, s._dt) for s in subnets])
    ticks = schedule.ticks

    windows = [_window(c) for c in connections]
    derived = _derived(connections, windows, schedule)
    horizons = _horizons(names, connections, windows, schedule)
    connection_plans = []
    connection_params = []
    for c, n_w in zip(connections, windows, strict=True):
        keys = [(dp.selection, dp.window) for dp in derived[c.source.name]]
        plan, params = _compile_connection(c, schedule, keys.index((c.selection, n_w)))
        connection_plans.append(plan)
        connection_params.append(params)

    plans = []
    params = {}
    for s in subnets:
        where = f"subnetwork '{s.name}'"
        _check_model_shapes(s.model, where)
        warn_out_of_range(s.model.param_spec, s.parameters, where)
        incoming = tuple(k for k, c in enumerate(connections) if c.target is s)
        stimulus_plans, stimulus_params = _stimuli(s, schedule)
        plans.append(
            SubnetPlan(
                name=s.name,
                size=s.size,
                dt=s._dt,
                ticks=ticks[s.name],
                dynamics=NodeBatched(s.model),
                stepper=discrete if s.method is None else STEPPERS[s.method],
                monitors=tuple(_monitor_plan(s, k) for k in range(s.n_monitors)),
                posts=_posts(s, [connections[k] for k in incoming]),
                incoming=incoming,
                horizon=horizons[s.name],
                derived=derived[s.name],
                state_noise=bool(s.state_noise),
                input_noise=bool(s.input_noise),
                stochastic=isinstance(s.model, DiscreteModel) and bool(s.model.stochastic),
                stimuli=stimulus_plans,
            )
        )
        theta = {name: jnp.asarray(v, dtype=float_dtype()) for name, v in s.parameters.items()}
        params[s.name] = SubnetParams(
            theta=theta, sigma=_sigma(s), sigma_in=_sigma_in(s), stimuli=stimulus_params
        )

    # The standard normals drawn ahead per superstep: state noise, input noise and a model's own.
    drawn = sum(
        (schedule.superstep // sp.ticks)
        * sp.size
        * (sp.n_state * sp.state_noise + sp.n_inputs * sp.input_noise + sp.n_eps)
        for sp in plans
    )
    net = NetworkPlan(
        schedule.dt_base,
        schedule.superstep,
        tuple(plans),
        tuple(connection_plans),
        noise_block=noise.block_size(drawn),
    )
    return net, Params(subnets=params, connections=tuple(connection_params))


def _check_names(subnets: Sequence[Subnetwork], connections: Sequence[Connection]) -> None:
    """Subnetworks, connections and stimuli share one namespace, that of `parameters=`."""
    named: dict[str, list[str]] = {}
    for s in subnets:
        named.setdefault(s.name, []).append(f"subnetwork '{s.name}'")
    for c in connections:
        if c.name is not None:
            named.setdefault(c.name, []).append(c.label)
    for s in subnets:
        for st in s.stimuli:
            if st.name is not None:
                named.setdefault(st.name, []).append(f"{st!r} of subnetwork '{s.name}'")
    repeated = {name: owners for name, owners in named.items() if len(owners) > 1}
    if repeated:
        spelled = "; ".join(f"'{name}': {', '.join(owners)}" for name, owners in repeated.items())
        raise ConfigurationError(
            "names must be unique across the network's subnetworks, connections and stimuli, "
            f"since parameters= refers to each by its name; repeated are {spelled}"
        )


def ordered_connections(
    subnets: Sequence[Subnetwork], connected: Sequence[Connection]
) -> list[Connection]:
    """Every connection of the network, in the order of `Params.connections`.

    Each target sums its incoming connections in this order: its own intra-connections, then
    those of the network. Neither depends on the order the subnetworks are listed in, so
    neither does the floating-point sum.
    """
    return [c for s in subnets for c in s._connections] + list(connected)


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


def _window(c: Connection) -> int:
    """n_w of a `mean` bridge, `max(1, floor(T_w / Delta_src))` with `T_w` defaulting to the
    target's dt; 1 for every other bridge, which reads single samples."""
    if c.bridge != "mean":
        return 1
    window = c.target._dt if c.window is None else c.window
    return max(1, math.floor(window / c.source._dt))


def _longest(c: Connection, schedule: Schedule) -> float:
    """The longest delay a connection may read with, in base ticks."""
    return float(delays.to_ticks(np.asarray(c.max_delay), schedule.dt_base))


# A derived buffer is shared by the connections agreeing on pi_src and n_w.
type _DerivedKey = tuple[PortSelection, int]


def _derived(
    connections: Sequence[Connection], windows: Sequence[int], schedule: Schedule
) -> dict[str, tuple[DerivedPlan, ...]]:
    """The derived buffers each subnetwork keeps: one per distinct (pi_src, n_w) among the
    connections reading it, sized by their delays. Sorted by that key, so that neither the
    order of the subnetworks nor that of the connections decides the layout of the state."""
    longest: dict[str, dict[_DerivedKey, float]] = {name: {} for name in schedule.ticks}
    for c, n_w in zip(connections, windows, strict=True):
        by_key = longest[c.source.name]
        key = (c.selection, n_w)
        by_key[key] = max(by_key.get(key, 0.0), _longest(c, schedule))

    def order(key: _DerivedKey) -> tuple[int, tuple[int, ...], tuple[float, ...]]:
        selection, n_w = key
        assert selection.coefficients is not None
        return n_w, selection.indices, selection.coefficients

    return {
        name: tuple(
            DerivedPlan(key[0], key[1], delays.horizon(by_key[key], schedule.ticks[name]))
            for key in sorted(by_key, key=order)
        )
        for name, by_key in longest.items()
    }


def _horizons(
    names: Sequence[str],
    connections: Sequence[Connection],
    windows: Sequence[int],
    schedule: Schedule,
) -> dict[str, int]:
    """History entries per subnetwork; 0 for one nothing reads.

    Sized by the longest delay anything reads it with, plus the widest averaging window: the
    windowed means are derived from the history, and at t = 0 they are derived from the past it
    holds, the oldest of them from `n_w - 1` samples further back.
    """
    longest = dict.fromkeys(names, -1.0)
    widest = dict.fromkeys(names, 0)
    for c, n_w in zip(connections, windows, strict=True):
        source = c.source.name
        longest[source] = max(longest[source], _longest(c, schedule))
        if n_w > 1:
            widest[source] = max(widest[source], n_w)
    return {
        name: 0
        if longest[name] < 0
        else delays.horizon(longest[name], schedule.ticks[name], widest[name])
        for name in names
    }


def _compile_connection(
    c: Connection, schedule: Schedule, buffer: int
) -> tuple[ConnectionPlan, ConnectionParams]:
    if c.bridge is None and c.source._dt != c.target._dt:
        raise ConfigurationError(
            f"{c.label}: the source and target step at different rates, so bridge= is required"
        )
    bridge = "floor" if c.bridge is None else c.bridge
    dtype = float_dtype()
    # Everything per pair goes into the layout of the weights: as it is for a dense connection,
    # edge by edge into (n_tgt, K) for a sparse one.
    layout = None if c.edges is None else sparse.layout(c.edges, _width(c))
    place = jnp.asarray if layout is None else layout.place
    delay_ticks = lengths = velocity = static = None
    if bridge in bridges.STATIC:
        # Fixed at configure time, where rounding up can be checked against causality.
        mode = "static"
        ms = np.zeros(()) if c.delays is None and c.lengths is None else _delays_ms(c)
        static = delays.to_ticks(ms, schedule.dt_base)
        _check_causal(c, bridge, ms, static, schedule)
        if layout is not None and static.ndim:
            static = layout.place_host(static)
    elif c.delays is not None:
        mode = "delays"
        delay_ticks = place(jnp.asarray(delays.to_ticks(c.delays, schedule.dt_base), dtype=dtype))
    elif c.lengths is not None:
        mode = "lengths"
        lengths = place(jnp.asarray(c.lengths, dtype=dtype))
        velocity = jnp.asarray(c.velocity, dtype=dtype)
    else:
        mode = "none"

    cols = None
    if layout is not None:
        assert c.edges is not None
        cols = jnp.asarray(layout.cols)
        message = sparse.padding(c.edges, _width(c), declared=_width(c) > c.edges.width)
        if message is not None:
            warnings.warn(f"{c.label}: {message}", PaddingWarning, stacklevel=2)
    _check_coupling(c, dtype)
    plan = ConnectionPlan(
        label=c.label,
        source=c.source.name,
        target=c.target.name,
        selection=c.selection,
        port=c.target.model.input_ports.index(c.target_port),
        reference=c.reference,
        coupling=c.coupling,
        bridge=bridge,
        delays=mode,
        static_delays=None if static is None else StaticArray.of(static),
        buffer=buffer,
        fan_in=c.fan_in,
    )
    params = ConnectionParams(
        weights=place(jnp.asarray(c.weights, dtype=dtype)),
        delays=delay_ticks,
        lengths=lengths,
        velocity=velocity,
        cols=cols,
    )
    return plan, params


def _width(c: Connection) -> int:
    assert c.fan_in is not None
    return c.fan_in


def _delays_ms(c: Connection) -> np.ndarray:
    if c.delays is not None:
        return c.delays
    assert c.lengths is not None and c.velocity is not None
    return c.lengths / c.velocity


def _check_causal(
    c: Connection, bridge: str, ms: np.ndarray, ticks: np.ndarray, schedule: Schedule
) -> None:
    """`ceil` and `nearest` may round a read up to a source sample after the reader's own tick;
    reject a delay for which they do, at any phase the target reads at."""
    m_src = schedule.ticks[c.source.name]
    m_tgt = schedule.ticks[c.target.name]
    # Pair by pair on the support, so padding never fails the check.
    shape = (c.target.size, c.source.size) if c.edges is None else (c.edges.nnz,)
    for r in read_phases(m_tgt, m_src, schedule.superstep):
        causal = np.broadcast_to(bridges.is_causal(bridges.read(bridge, ticks, m_src, r), r), shape)
        if not causal.all():
            first = np.argwhere(~causal)[0]
            tau = float(np.broadcast_to(ms, shape)[tuple(first)])
            if c.edges is None:
                i, j = first
            else:
                i, j = c.edges.rows[first[0]], c.edges.cols[first[0]]
            raise ConfigurationError(
                f"{c.label}: bridge '{bridge}' would read the source ahead of the target's own "
                f"time, for the delay of {tau:g} ms from source node {j} to target node {i}: "
                f"the target steps between the grid points of the slower source "
                f"(dt = {timegrid.format_ms(c.source._dt)}). Use a delay of at least one source "
                "step, or bridge 'floor' or 'linear'"
            )


def _sigma(s: Subnetwork) -> Array | None:
    """The diagonal of Sigma, one column per state variable, zero where none is set."""
    if not s.state_noise:
        return None
    columns = [s.state_noise.get(var, np.zeros(s.size)) for var in s.model.state_vars]
    return jnp.asarray(np.stack(columns, axis=-1), dtype=float_dtype())


def _sigma_in(s: Subnetwork) -> Array | None:
    """sigma_in, one column per input port, zero where none is set."""
    if not s.input_noise:
        return None
    columns = [s.input_noise.get(port, np.zeros(s.size)) for port in s.model.input_ports]
    return jnp.asarray(np.stack(columns, axis=-1), dtype=float_dtype())


def _stimuli(
    s: Subnetwork, schedule: Schedule
) -> tuple[tuple[StimulusPlan, ...], tuple[StimulusParams, ...]]:
    plans = []
    params = []
    dtype = float_dtype()
    for stimulus, resolved in zip(s.stimuli, s._resolved, strict=True):
        series = (
            stimulus._read(s._dt, schedule.dt_base) if isinstance(stimulus, TimeSeries) else None
        )
        plans.append(
            StimulusPlan(
                port=s.model.input_ports.index(stimulus.port),
                course=None if series is not None else StimulusBatched(stimulus, s.size),
                series=series,
            )
        )
        params.append(
            StimulusParams(
                weights=jnp.asarray(resolved.weights, dtype=dtype),
                theta={name: jnp.asarray(v, dtype=dtype) for name, v in resolved.theta.items()},
                values=None if resolved.values is None else jnp.asarray(resolved.values, dtype),
            )
        )
    return tuple(plans), tuple(params)


def _posts(s: Subnetwork, incoming: Sequence[Connection]) -> tuple[PostFn | None, ...]:
    """h_post per input port, checked: only a port something drives -- a coupling or a
    stimulus -- may transform its input, since the runtime applies post unconditionally and
    h_post(0) would be injected."""
    connected = {c.target_port for c in incoming} | {st.port for st in s.stimuli}
    for port, post in s.posts.items():
        if post is None:
            continue
        where = f"subnetwork '{s.name}', port '{port}'"
        if port not in connected:
            raise ConfigurationError(
                f"{where}: a post-synaptic transformation is set, but no coupling or stimulus "
                "drives the port; an undriven port must keep the identity"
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
    shape = (c.target.size, c.source.size if c.fan_in is None else c.fan_in)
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
    transform = monitor._transform(s._dt)
    return MonitorPlan(selection, dt, n_dt, n_window, n_ahead, s._dt, transform)


def _check_model_shapes(model: ContinuousModel | DiscreteModel, where: str) -> None:
    """Trace the single-node functions abstractly, so a shape bug is reported by name here
    rather than as a broadcasting error deep inside the scan."""
    dtype = float_dtype()
    x = jax.ShapeDtypeStruct((len(model.state_vars),), dtype)
    u = jax.ShapeDtypeStruct((len(model.input_ports),), dtype)
    theta = {name: jax.ShapeDtypeStruct((), dtype) for name in model.param_spec}
    label = f"{where}: {type(model).__name__}"

    if isinstance(model, DiscreteModel):
        eps = jax.ShapeDtypeStruct((model.n_eps,), dtype) if model.stochastic else None
        dx = jax.eval_shape(model.step, x, theta, u, eps)
        name = "step"
    else:
        dx = jax.eval_shape(model.dfun, x, theta, u)
        name = "dfun"
    if getattr(dx, "shape", None) != x.shape:
        raise ConfigurationError(
            f"{label}.{name} returns shape {getattr(dx, 'shape', None)} for one node; expected "
            f"{x.shape}, one entry per state variable"
        )
    y = jax.eval_shape(model.observe, x, theta)
    expected = (len(model.output_ports),)
    if y.shape != expected:
        raise ConfigurationError(
            f"{label}.observe returns shape {y.shape} for one node; expected {expected}, one "
            "entry per output port"
        )
