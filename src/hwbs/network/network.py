"""The Network: configure() and simulate()."""

from collections.abc import Mapping, Sequence
from fractions import Fraction
from typing import Any

import jax

from hwbs import timegrid
from hwbs.connectivity.connection import Connection
from hwbs.connectivity.coupling import Coupling
from hwbs.connectivity.select import Reduction
from hwbs.errors import ConfigurationError
from hwbs.network.compile import compile_network, complete, ordered_connections
from hwbs.network.parameters import override
from hwbs.network.plan import NetworkPlan, Params, Plan
from hwbs.network.subnetwork import Subnetwork
from hwbs.result import Result, Series
from hwbs.runtime import loop
from hwbs.runtime.state import InitSpec, SimState, check_state, initial_state
from hwbs.typing import ArrayLike, Key, PortName, Time


class Network:
    """A whole network, composed of one or more subnetworks."""

    def __init__(self, subnetworks: Sequence[Subnetwork]) -> None:
        subnets = tuple(subnetworks)
        if not subnets:
            raise ConfigurationError("a network needs at least one subnetwork")
        for s in subnets:
            if not isinstance(s, Subnetwork):
                raise TypeError(f"expected Subnetwork, got {type(s).__name__}")
            if sum(t is s for t in subnets) > 1:
                raise ConfigurationError(f"subnetwork '{s.name}' is listed more than once")
            if s._network is not None:
                raise ConfigurationError(
                    f"subnetwork '{s.name}' already belongs to another network"
                )
        for s in subnets:
            s._network = self
        self._subnets = subnets
        self._connections: list[Connection] = []
        # Bumped by `connect`; together with the subnetworks' own revisions, it tells when the
        # cached plan is stale.
        self._revision = 0
        self._structure: tuple[tuple[int, ...], NetworkPlan, Params] | None = None
        self._plans: dict[tuple[Fraction, Fraction], Plan] = {}

    @property
    def subnetworks(self) -> tuple[Subnetwork, ...]:
        return self._subnets

    @property
    def connections(self) -> tuple[Connection, ...]:
        """The connections declared through `connect`, in declaration order."""
        return tuple(self._connections)

    def connect(
        self,
        *,
        source: tuple[Subnetwork, PortName | Sequence[PortName]],
        target: tuple[Subnetwork, PortName],
        weights: ArrayLike,
        reduce_ports: Reduction | None = None,
        coupling: Coupling | None = None,
        ref_port: PortName | None = None,
        delays: ArrayLike | None = None,
        lengths: ArrayLike | None = None,
        velocity: float | None = None,
        max_delay: Time | None = None,
        min_velocity: float | None = None,
        bridge: str | None = None,
        window: Time | None = None,
        max_fan_in: int | None = None,
    ) -> Connection:
        """Connect output port(s) of one subnetwork to an input port of another,
        `weights[to, from]` of shape `(n_tgt, n_src)`.

        `source` is `(subnetwork, port)` or `(subnetwork, [ports])`, the latter with
        `reduce_ports`; `target` is `(subnetwork, port)`. Both subnetworks must be part of this
        network, and may be the same one: `Subnetwork.connect` is this call with
        `source is target`. The remaining arguments are those of `Subnetwork.connect`.

        Returns the connection, the handle `simulate(parameters=...)` addresses it by.
        """
        where = f"connection {len(self._connections)} of the network"
        src = self._endpoint(source, "source", where)
        tgt = self._endpoint(target, "target", where)
        connection = Connection(
            source=source,
            target=target,
            weights=weights,
            label=f"{where} ('{src.name}' -> '{tgt.name}')",
            lengths=lengths,
            velocity=velocity,
            delays=delays,
            reduce_ports=reduce_ports,
            coupling=coupling,
            ref_port=ref_port,
            bridge=bridge,
            window=window,
            max_delay=max_delay,
            min_velocity=min_velocity,
            max_fan_in=max_fan_in,
        )
        self._connections.append(connection)
        self._revision += 1
        return connection

    def _endpoint(self, end: object, what: str, where: str) -> Subnetwork:
        if not (isinstance(end, tuple) and len(end) == 2 and isinstance(end[0], Subnetwork)):
            hint = ""
            if isinstance(end, str) or (
                isinstance(end, Sequence) and all(isinstance(e, str) for e in end)
            ):
                hint = "; for a connection within one subnetwork, use Subnetwork.connect"
            raise TypeError(
                f"{where}: {what}= must be a pair (subnetwork, port), got {end!r}{hint}"
            )
        subnet = end[0]
        if not any(subnet is s for s in self._subnets):
            raise ConfigurationError(
                f"{where}: {what} subnetwork '{subnet.name}' is not part of this network"
            )
        return subnet

    def configure(self, T: Time | None = None, warmup: Time | None = None) -> None:
        """Validate the network and build its plan. Optional: `simulate()` calls it.

        Without `T` this is the structural part: names resolved, shapes checked, schedule
        built. With `T` (and `warmup`), the run lengths are fixed as well -- as `simulate()`
        would with the same values, only earlier.
        """
        if T is None:
            if warmup is not None:
                raise ConfigurationError("warmup= is given without T=")
            self._configure_structure()
        else:
            self._plan(T, warmup)

    def simulate(
        self,
        *,
        T: Time,
        init: Mapping[str, InitSpec] | None = None,
        state: SimState | None = None,
        history: Mapping[str, ArrayLike] | None = None,
        key: Key | int | None = None,
        warmup: Time | None = None,
        parameters: Mapping[Any, Any] | None = None,
    ) -> Result:
        """Run for `T` ms, after `warmup` ms whose output is discarded.

        Exactly one of `init` (initial conditions by subnetwork name) and `state` (the
        `final_state` of an earlier result, to continue it) is given.

        With `init`, the past of the observables is taken to have rested at the initial state.
        `history` gives it explicitly instead, by subnetwork name: a `(horizon, n_nodes, d_y)`
        array in time order, its last entry at t = 0 and the one before at t = -dt. The horizon
        follows from the largest delay reading the subnetwork; a wrong shape is reported with
        the expected one.

        `key` seeds the noise, a JAX PRNG key or an integer; it defaults to a fixed seed, so a
        run is reproducible unless given another. Each subnetwork's stream is derived from it by
        name. A `state` carries its streams onwards, so `key` goes with `init` too.

        `parameters` replaces configured values for this run only, in the units and under the
        names of the spec: by subnetwork name, a dict with any of `'parameters'` (theta by
        name), `'state_noise'` and `'input_noise'` (amplitudes by the name given to
        `set_state_noise` / `set_input_noise`); by the connection `connect()` returned, a dict
        with any of `'weights'`, `'delays'` (ms), `'lengths'` and `'velocity'`. The values
        may be traced, so this is the route to sweeps with `vmap` and gradients with `grad`;
        none of them recompiles. What draws, and how far a connection may reach, are fixed by
        the spec: delays stay within `max_delay`, checked here unless traced.

        A sparse connection takes its per-edge values edge by edge, `(nnz,)` in the order of a
        canonical CSR matrix's `.data` (`connection.edges`); `delays` and `lengths` may also be
        a matrix read on the edges. A scipy sparse `weights` replaces the pattern itself: given
        concretely, and with rows no wider than the connection's `max_fan_in`.
        """
        if (init is None) == (state is None):
            raise ConfigurationError("give exactly one of init= and state=")
        if history is not None and state is not None:
            raise ConfigurationError("history= goes with init=; a state= carries its own history")
        if key is not None and state is not None:
            raise ConfigurationError("key= goes with init=; a state= carries its own PRNG keys")
        plan = self._plan(T, warmup)
        _, net, params = self._configure_structure()
        if parameters is not None:
            connections = ordered_connections(self._subnets, self._connections)
            params = override(net, params, self._subnets, connections, parameters)

        if init is not None:
            start = initial_state(net, params, init, history, key)
        else:
            assert state is not None
            start = check_state(net, state)

        if plan.n_warmup:
            start = loop.advance(net, plan.n_warmup, params, start)
        final, outputs = loop.record(net, plan.run, params, start)

        # A sample is labelled by its window's reference point: the step completing it, less the
        # lookahead (design.md §4.6).
        series = {
            sp.name: tuple(
                Series(time=timegrid.grid_times(n, mp.dt, offset=mp.ahead), data=data)
                for mp, n, data in zip(sp.monitors, n_samples, outputs[sp.name], strict=True)
            )
            for sp, n_samples in zip(net.subnets, plan.run.n_samples, strict=True)
        }
        return Result(series, final)

    def _configure_structure(self) -> tuple[tuple[int, ...], NetworkPlan, Params]:
        revisions = (self._revision, *(s._revision for s in self._subnets))
        if self._structure is None or self._structure[0] != revisions:
            # Evaluated now even when the first simulate() is inside a jit or a vmap: the
            # configured Params are cached on the network, and must not be that trace's tracers.
            with jax.ensure_compile_time_eval():
                net, params = compile_network(self._subnets, self._connections)
            self._structure = (revisions, net, params)
            self._plans.clear()
        return self._structure

    def _plan(self, T: Time, warmup: Time | None) -> Plan:
        _, net, _ = self._configure_structure()
        key = (
            timegrid.as_time(T, "T"),
            timegrid.as_time(0 if warmup is None else warmup, "warmup", allow_zero=True),
        )
        if key not in self._plans:
            self._plans[key] = complete(net, *key)
        return self._plans[key]

    def __repr__(self) -> str:
        return f"Network([{', '.join(repr(s.name) for s in self._subnets)}])"
