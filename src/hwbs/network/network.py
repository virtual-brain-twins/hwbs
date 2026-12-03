"""The Network: configure() and simulate()."""

from collections.abc import Mapping, Sequence
from fractions import Fraction
from typing import Any

import jax
import numpy as np

from hwbs import timegrid
from hwbs.connectivity.connection import Connection
from hwbs.connectivity.select import Reduction
from hwbs.coupling import Coupling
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
        name: str | None = None,
    ) -> Connection:
        """Connect output port(s) of one subnetwork to an input port of another.

        The arguments are those of `Subnetwork.connect`, except that each endpoint names its
        subnetwork. `Subnetwork.connect` is this call with the same subnetwork at both ends.

        Between subnetworks of different time steps, `bridge` is required: how a slow source is
        read at a fast target's steps (typically `'linear'`), or a fast one at a slow target's
        (typically `'mean'`), is a modeling choice, so it is never made silently. No bridge
        delivers a source value from later than the reader's own time.

        Args:
            source: `(subnetwork, port)`, or `(subnetwork, [ports])` with `reduce_ports`.
            target: `(subnetwork, port)`, an input port.
            weights: `(n_target, n_source)`, indexed `[to, from]`; dense or scipy sparse.

        Returns:
            The connection. For a sparse one, its `edges` give the order of per-edge overrides.
        """
        where = (
            f"connection {len(self._connections)} of the network"
            if name is None
            else f"connection '{name}'"
        )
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
            name=name,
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
        parameters: Mapping[str, Any] | None = None,
    ) -> Result:
        """Run for `T` ms, after `warmup` ms whose output is discarded.

        The first call with a given `T` and `warmup` compiles, as does the first after the spec
        changes; values given through `init`, `state`, `key` and `parameters` never recompile.
        `configure()` is called as needed.

        Args:
            T: The length of the recorded run, ms.
            init: Initial conditions for every subnetwork, by name: an `(n_nodes, n_state)`
                array, a dict `{state_var: scalar or (n_nodes,)}`, or `'zeros'`. A delay
                reaching back before the start reads this state, as if the network had rested
                in it, unless `history` is given. Exactly one of `init` and `state` is given.
            state: The `final_state` of an earlier result, to continue it: history, noise
                streams, monitors and the simulation clock included, so a run split in two
                equals the run in one, and its time labels continue where the first stopped.
            history: With `init`, the past of the observables by subnetwork name, instead of
                the resting one: `(horizon, n_nodes, n_output_ports)` in time order, its last
                entry at t = 0. A wrong shape is reported with the expected one.
            key: Seeds the noise; a JAX PRNG key or an integer. Defaults to a fixed seed, so
                runs are reproducible. Goes with `init`; a `state` carries its own streams.
            warmup: Run this long first, ms, and record nothing. Monitors run through it, so a
                stateful one (`Bold`) starts the recorded run past its own transient. From
                `init`, the simulation clock reads `t = 0` at its end, so stimuli see the
                warm-up at negative times.
            parameters: Overrides for this run only, in the units of the spec. Each key is the
                name of what it overrides: a subnetwork, or a connection or stimulus given
                `name=`. Each value is a dict:

                - for a subnetwork: any of `'parameters'` (model parameters by name),
                  `'state_noise'` and `'input_noise'` (sigma, by the name given to
                  `set_state_noise` / `set_input_noise`);
                - for a connection: any of `'weights'`, and the delays as the connection was
                  declared: `'delays'` (ms), or `'lengths'` and `'velocity'`. With bridge
                  `'ceil'` or `'nearest'`, its delays are fixed;
                - for a stimulus: any of `'weights'`, its parameters by name, and `'values'`
                  for a `TimeSeries`.

                A per-node value (model parameters, noise amplitudes, a stimulus's weights and
                parameters) is a scalar, which applies to every node, or a `(size,)` array,
                whichever form the spec used. A connection's weights, delays and lengths are
                `(n_tgt, n_src)` matrices and its velocity a scalar; a sparse connection takes
                per-edge values `(nnz,)` in the order of `connection.edges`, and a scipy sparse
                `weights` replaces the pattern, with rows no wider than `max_fan_in`.

                The values may be JAX tracers, so this is the route to sweeps with `vmap` and
                gradients with `grad`, over single values or the whole dict. Noise overrides
                change amplitudes only: whether a subnetwork draws is fixed by the spec. Delays
                must stay within the connection's `max_delay`, checked here unless traced.

        Returns:
            The monitor outputs and the final state.

        Examples:
            A model parameter (here one value per node), a connection and a stimulus,
            overridden for one run:

            ```python
            import numpy as np
            import hwbs
            from hwbs.models import WilsonCowan
            from hwbs.monitors import TemporalAverage
            from hwbs.stimuli import Pulse

            n = 8
            rng = np.random.default_rng(0)
            W, L = rng.uniform(0, 0.4, (n, n)), rng.uniform(10, 80, (n, n))  # lengths in mm

            cortex = hwbs.Subnetwork(WilsonCowan(), name="cortex", size=n, method="heun", dt=0.1)
            cortex.connect(
                weights=W, source="e", target="e", lengths=L, velocity=5.0, name="local"
            )
            cortex.set_stimuli(Pulse("e", amplitude=40.0, onset=200.0, duration=50.0, name="tms"))
            cortex.set_monitors(TemporalAverage("e", dt=1.0))
            net = hwbs.Network([cortex])

            # P is WilsonCowan's external drive to e. The velocity may only rise: slower, the
            # delays would outgrow the history the connection was sized for (max_delay).
            res = net.simulate(init={"cortex": "zeros"}, T=1000.0, parameters={
                "cortex": {"parameters": {"P": np.linspace(1.0, 1.5, n)}},
                "local": {"weights": 0.5 * W, "velocity": 8.0},
                "tms": {"amplitude": 80.0},
            })
            ```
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

        warmup_ticks = plan.n_warmup * net.superstep
        if init is not None:
            # The clock starts at the end of the warm-up, so the recording starts at t = 0.
            start = initial_state(net, params, init, history, key, origin=warmup_ticks)
            elapsed = Fraction(0)
        else:
            assert state is not None
            start = check_state(net, state)
            elapsed = _elapsed(start, warmup_ticks) * net.dt_base

        if plan.n_warmup:
            start = loop.advance(net, plan.n_warmup, params, start)
        final, outputs = loop.record(net, plan.run, params, start)

        # A sample is labelled by its window's reference point on the simulation clock: the step
        # completing it, less the lookahead.
        series = {
            sp.name: tuple(
                Series(time=timegrid.grid_times(n, mp.dt, offset=mp.ahead - elapsed), data=data)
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


def _elapsed(state: SimState, warmup_ticks: int) -> int:
    """Where on the simulation clock a run continued from `state` starts recording, in base
    ticks: the labels need it on the host, as an integer."""
    try:
        n = int(np.asarray(state.n))
        origin = int(np.asarray(state.origin))
    except (jax.errors.TracerArrayConversionError, jax.errors.ConcretizationTypeError):
        raise NotImplementedError(
            "simulate(state=...) with a traced state: the time labels of a continued run "
            "follow the clock the state carries, which is not known while it is traced. "
            "Continue from a concrete state, or start from init="
        ) from None
    return n + warmup_ticks - origin
