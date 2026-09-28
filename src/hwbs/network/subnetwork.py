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
from hwbs.integrate import STEPPERS
from hwbs.models.base import ContinuousModel, DiscreteModel, validate_model
from hwbs.models.params import resolve_parameters
from hwbs.monitors import select
from hwbs.monitors.temporal import TemporalAverage, resolve_timing
from hwbs.ports import Post, PostFn, resolve_post
from hwbs.timegrid import as_time
from hwbs.typing import ArrayLike, PortName, Time

if TYPE_CHECKING:
    from hwbs.network.network import Network


class Subnetwork:
    """A group of nodes sharing one model, one integration method and one time step.

    Per-node parameters are given by name: a scalar broadcasts over nodes, an array must be
    `(size,)`. A continuous-time model requires `method` and `dt` (ms).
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
        if isinstance(model, DiscreteModel):
            raise NotImplementedError(f"{where}: discrete-time models are not supported yet")
        if not isinstance(model, ContinuousModel):
            raise TypeError(f"{where}: model must be a ContinuousModel, got {type(model).__name__}")
        validate_model(model)
        if isinstance(size, bool) or not isinstance(size, int | np.integer) or size < 1:
            raise ConfigurationError(f"{where}: size must be a positive integer, got {size!r}")

        if method is None or dt is None:
            raise ConfigurationError(f"{where}: a continuous-time model needs both method= and dt=")
        if method not in STEPPERS:
            raise ConfigurationError(
                f"{where}: unknown method '{method}'; available are {sorted(STEPPERS)}"
            )

        self._model = model
        self._name = name
        self._size = int(size)
        self._method = method
        self._dt: Fraction = as_time(dt, f"dt of {where}")
        self._parameters = resolve_parameters(model.param_spec, parameters or {}, self._size, where)
        self._monitors: tuple[TemporalAverage, ...] = ()
        self._connections: list[Connection] = []
        self._posts: dict[PortName, PostFn | None] = {}
        self._network: Network | None = None
        # Bumped by every mutation, so a network knows when its cached plan is stale.
        self._revision = 0

    @property
    def model(self) -> ContinuousModel:
        return self._model

    @property
    def name(self) -> str:
        return self._name

    @property
    def size(self) -> int:
        return self._size

    @property
    def method(self) -> str:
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

    def add_intra_connections(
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
        max_nnz: int | None = None,
    ) -> None:
        """Connect this subnetwork's nodes among themselves, `weights[to, from]`.

        `source` names the output port(s) read, `target` the input port driven. With several
        source ports, `reduce_ports` ('sum', 'mean' or coefficients) is required. Delays are
        `delays=` in ms, or `lengths=` in mm with a `velocity=` in mm/ms; see `Connection`.
        """
        label = f"intra-connection {len(self._connections)} of subnetwork '{self._name}'"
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
            max_nnz=max_nnz,
        )
        self._connections.append(connection)
        self._revision += 1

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

    def __repr__(self) -> str:
        return (
            f"Subnetwork({type(self._model).__name__}, name='{self._name}', size={self._size}, "
            f"method='{self._method}', dt={self.dt})"
        )
