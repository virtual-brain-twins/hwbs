"""The Subnetwork spec (design.md §4.2)."""

from collections.abc import Mapping, Sequence
from fractions import Fraction
from types import MappingProxyType
from typing import TYPE_CHECKING

import numpy as np

from hwbs.connectivity.connection import Connection
from hwbs.connectivity.coupling import Coupling
from hwbs.connectivity.select import Reduction
from hwbs.errors import ConfigurationError, PortError
from hwbs.integrate import STEPPERS, STOCHASTIC, STOCHASTIC_COUNTERPART
from hwbs.models.base import ContinuousModel, DiscreteModel, validate_model
from hwbs.models.params import resolve_parameters
from hwbs.monitors import select
from hwbs.monitors.temporal import TemporalAverage, resolve_timing
from hwbs.noise import amplitude, state_variable
from hwbs.ports import Post, PostFn, resolve_post
from hwbs.timegrid import as_time, format_ms
from hwbs.typing import ArrayLike, PortName, Time

if TYPE_CHECKING:
    from hwbs.network.network import Network


class Subnetwork:
    """A group of nodes sharing one model, one integration method and one time step.

    Per-node parameters are given by name: a scalar broadcasts over nodes, an array must be
    `(size,)`. A continuous-time model requires `method` and `dt` (ms); a discrete-time model
    steps at its own intrinsic `dt` and takes neither.
    """

    def __init__(
        self,
        model: ContinuousModel | DiscreteModel,
        *,
        name: str,
        size: int,
        parameters: Mapping[str, ArrayLike] | None = None,
        method: str | None = None,
        dt: Time | None = None,
    ) -> None:
        if not isinstance(name, str) or not name:
            raise ConfigurationError(f"subnetwork name must be a non-empty string, got {name!r}")
        where = f"subnetwork '{name}'"
        if not isinstance(model, DiscreteModel | ContinuousModel):
            raise TypeError(
                f"{where}: model must be a ContinuousModel or a DiscreteModel, got "
                f"{type(model).__name__}"
            )
        validate_model(model)
        if isinstance(size, bool) or not isinstance(size, int | np.integer) or size < 1:
            raise ConfigurationError(f"{where}: size must be a positive integer, got {size!r}")

        if isinstance(model, DiscreteModel):
            # The step of a trained model is its training sampling interval: not ours to choose.
            if method is not None:
                raise ConfigurationError(
                    f"{where}: a discrete-time model is not integrated, so it takes no method="
                )
            intrinsic = as_time(model.dt, f"dt of model {type(model).__name__}")
            if dt is not None and as_time(dt, f"dt of {where}") != intrinsic:
                raise ConfigurationError(
                    f"{where}: dt = {format_ms(as_time(dt, 'dt'))} conflicts with the intrinsic "
                    f"dt = {format_ms(intrinsic)} of the discrete-time model "
                    f"{type(model).__name__}; omit dt="
                )
            self._dt: Fraction = intrinsic
        else:
            if method is None or dt is None:
                raise ConfigurationError(
                    f"{where}: a continuous-time model needs both method= and dt="
                )
            if method not in STEPPERS:
                raise ConfigurationError(
                    f"{where}: unknown method '{method}'; available are {sorted(STEPPERS)}"
                )
            self._dt = as_time(dt, f"dt of {where}")

        self._model = model
        self._name = name
        self._size = int(size)
        self._method = method
        self._parameters = resolve_parameters(model.param_spec, parameters or {}, self._size, where)
        self._monitors: tuple[TemporalAverage, ...] = ()
        self._connections: list[Connection] = []
        self._posts: dict[PortName, PostFn | None] = {}
        self._state_noise: dict[str, np.ndarray] = {}
        self._input_noise: dict[PortName, np.ndarray] = {}
        self._network: Network | None = None
        # Bumped by every mutation, so a network knows when its cached plan is stale.
        self._revision = 0

    @property
    def model(self) -> ContinuousModel | DiscreteModel:
        return self._model

    @property
    def discrete(self) -> bool:
        """Whether the model is a discrete-time one."""
        return isinstance(self._model, DiscreteModel)

    @property
    def name(self) -> str:
        return self._name

    @property
    def size(self) -> int:
        return self._size

    @property
    def method(self) -> str | None:
        """The integration method; None for a discrete-time model, which is not integrated."""
        return self._method

    @property
    def dt(self) -> float:
        """Time step in ms. Held exactly; this is its nearest float."""
        return float(self._dt)

    @property
    def parameters(self) -> Mapping[str, np.ndarray]:
        """Resolved per-node parameters, one read-only `(size,)` array per name."""
        return MappingProxyType(self._parameters)

    @property
    def monitors(self) -> tuple[TemporalAverage, ...]:
        return self._monitors

    @property
    def n_monitors(self) -> int:
        return len(self._monitors)

    @property
    def connections(self) -> tuple[Connection, ...]:
        """The connections declared through this subnetwork, in declaration order."""
        return tuple(self._connections)

    @property
    def posts(self) -> Mapping[PortName, PostFn | None]:
        """h_post of each input port set with `set_post`; None is the identity."""
        return MappingProxyType(self._posts)

    @property
    def state_noise(self) -> Mapping[str, np.ndarray]:
        """The diffusion coefficient of each state variable given noise, `(size,)` per name, in
        [state] * ms^-1/2."""
        return MappingProxyType(self._state_noise)

    @property
    def input_noise(self) -> Mapping[PortName, np.ndarray]:
        """The per-step amplitude of the noise on each input port given some, `(size,)` per
        port, in the units of the port."""
        return MappingProxyType(self._input_noise)

    def set_monitors(self, *monitors: TemporalAverage) -> None:
        """Replace the monitor list. Port names and time steps are checked here."""
        for k, monitor in enumerate(monitors):
            if not isinstance(monitor, TemporalAverage):
                raise TypeError(
                    f"subnetwork '{self._name}': monitor {k} is a {type(monitor).__name__}, "
                    "not a monitor"
                )
            where = f"monitor {k} of subnetwork '{self._name}'"
            select.resolve(monitor.ports, monitor.reduce_ports, self._model.output_ports, where)
            resolve_timing(monitor, self._dt, where)
        self._monitors = tuple(monitors)
        self._revision += 1

    def connect(
        self,
        *,
        weights: ArrayLike,
        source: PortName | Sequence[PortName],
        target: PortName,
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
        """Connect this subnetwork's nodes among themselves, `weights[to, from]`.

        `source` names the output port(s) read, `target` the input port driven. With several
        source ports, `reduce_ports` ('sum', 'mean' or coefficients) is required. Delays are
        `delays=` in ms, or `lengths=` in mm with a `velocity=` in mm/ms. `weights` may be a
        scipy sparse matrix, its stored entries -- explicit zeros included -- the edges, with
        `max_fan_in=` bounding the edges arriving at any one node; see `Connection`.

        Returns the connection, the handle `simulate(parameters=...)` addresses it by.
        """
        label = f"intra-connection {len(self._connections)} of subnetwork '{self._name}'"
        # The likely slip is Network.connect's (subnetwork, port) spelling, which would
        # otherwise surface as an unknown port.
        for what, end in (("source", source), ("target", target)):
            if isinstance(end, tuple) and any(isinstance(e, Subnetwork) for e in end):
                raise TypeError(
                    f"{label}: {what}= names a subnetwork; Subnetwork.connect connects "
                    f"'{self._name}' to itself and takes port names only. For a connection "
                    "between subnetworks, use Network.connect"
                )
        connection = Connection(
            source=(self, source),
            target=(self, target),
            weights=weights,
            label=label,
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

    def set_post(self, port: PortName, post: Post) -> None:
        """Set h_post of an input port: 'identity', 'tanh', 'sigmoid', 'relu', or a function.

        It is applied once to the sum of every coupling targeting the port, elementwise over
        the nodes. A function must be hashable, as functions are; it is part of the compiled
        plan.
        """
        where = f"subnetwork '{self._name}'"
        if port not in self._model.input_ports:
            raise PortError(
                f"{where}: '{port}' not among the input ports {list(self._model.input_ports)}"
            )
        self._posts[port] = resolve_post(post, f"{where}, port '{port}'")
        self._revision += 1

    def set_state_noise(self, name: str, *, sigma: ArrayLike) -> None:
        """Set one diagonal entry of the state-noise diffusion coefficient Sigma.

        `name` is an input port that enters its state equation additively -- a handle on the
        state variable it feeds, not input noise, so h_post does not apply -- or else a state
        variable. `sigma` is in [state] * ms^-1/2, so the noise accumulated over a fixed interval
        does not depend on dt; a scalar broadcasts over nodes, a `(size,)` array gives it per
        node. Noise needs a stochastic method, unless the model is a discrete-time one.
        """
        where = f"subnetwork '{self._name}'"
        var = state_variable(self._model, name, where)
        value = amplitude(sigma, self._size, f"{where}, state noise on '{name}'")
        if self._method is not None and self._method not in STOCHASTIC:
            counterpart = STOCHASTIC_COUNTERPART.get(self._method)
            instead = f"'{counterpart}'" if counterpart else f"one of {sorted(STOCHASTIC)}"
            raise ConfigurationError(
                f"{where}: state noise needs a stochastic method, and '{self._method}' is not "
                f"one; use {instead}"
            )
        self._state_noise[var] = value
        self._revision += 1

    def set_input_noise(self, port: PortName, *, sigma: ArrayLike) -> None:
        """Add noise to an input port of a discrete-time model: `sigma * eta`, eta standard
        normal per node and step, after h_post.

        `sigma` is a per-step amplitude in the units of the port, with no sqrt(dt): a trained
        model's dt is fixed. A scalar broadcasts over nodes, a `(size,)` array gives it per node.
        A port nothing couples into may carry it, and is then driven by the noise alone.
        """
        where = f"subnetwork '{self._name}'"
        if not self.discrete:
            # A continuous-time port is generally consumed non-linearly, and the SDE formalism
            # gives a non-linear function of white noise no meaning (modeling.md).
            raise ConfigurationError(
                f"{where}: input noise is for discrete-time models only; for a continuous-time "
                "model, set state noise on the state variable instead (set_state_noise)"
            )
        if port not in self._model.input_ports:
            raise PortError(
                f"{where}: '{port}' not among the input ports {list(self._model.input_ports)}"
            )
        self._input_noise[port] = amplitude(sigma, self._size, f"{where}, input noise on '{port}'")
        self._revision += 1

    def __repr__(self) -> str:
        method = "" if self._method is None else f"method='{self._method}', "
        return (
            f"Subnetwork({type(self._model).__name__}, name='{self._name}', size={self._size}, "
            f"{method}dt={self.dt})"
        )
