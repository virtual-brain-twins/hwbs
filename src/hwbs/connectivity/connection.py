"""The Connection spec: one coupling c (design.md §4.3).

Everything a single connection can check about itself is checked here, when it is declared:
port names, matrix shapes, the delay specification against its bound. What needs the whole
network -- rates, the schedule, the horizon -- waits for `configure()`.
"""

import math
from collections.abc import Sequence
from fractions import Fraction
from typing import TYPE_CHECKING

import numpy as np
import scipy.sparse

from hwbs.connectivity import bridge as bridges
from hwbs.connectivity import select
from hwbs.connectivity.coupling import Coupling, Direct
from hwbs.connectivity.select import PortSelection, Reduction
from hwbs.errors import ConfigurationError, PortError
from hwbs.timegrid import as_time
from hwbs.typing import ArrayLike, PortName, Time

if TYPE_CHECKING:
    from hwbs.network.subnetwork import Subnetwork


class Connection:
    """W^c, D^c, pi^c_src, pi^c_tgt, h^c_pre and the bridge of one coupling.

    Built by `Subnetwork.add_intra_connections()`, which is the user-facing spelling; the
    arguments here are its full parameter set. Delays are given either as `delays=` (ms) or as
    `lengths=` (mm) with a `velocity=` (mm/ms). `max_delay=` (or, with lengths, `min_velocity=`)
    bounds them, and so sizes the history; it defaults to the largest delay given.
    """

    def __init__(
        self,
        *,
        source: "tuple[Subnetwork, PortName | Sequence[PortName]]",
        target: "tuple[Subnetwork, PortName]",
        weights: ArrayLike,
        label: str,
        lengths: ArrayLike | None = None,
        velocity: float | None = None,
        delays: ArrayLike | None = None,
        reduce_ports: Reduction | None = None,
        coupling: Coupling | None = None,
        ref_port: PortName | None = None,
        bridge: str | None = None,
        window: Time | None = None,
        max_delay: Time | None = None,
        min_velocity: float | None = None,
        max_nnz: int | None = None,
    ) -> None:
        where = label
        src_subnet, src_ports = source
        tgt_subnet, tgt_port = target
        shape = (tgt_subnet.size, src_subnet.size)

        # pi_src: scalar-valued, so a reduction is required exactly when several ports are named.
        names = select.port_names(src_ports)
        if reduce_ports is None:
            if len(names) > 1:
                raise ConfigurationError(
                    f"{where}: source= names several ports {list(names)}, so reduce_ports= is "
                    "required ('sum', 'mean' or a sequence of coefficients)"
                )
            reduce_ports = "sum"
        names, reduction = select.normalize(names, reduce_ports, allow_none=False)
        self.source_ports = names
        self.selection: PortSelection = select.resolve(
            names, reduction, src_subnet.model.output_ports, f"{where}: source"
        )

        if not isinstance(tgt_port, str):
            raise ConfigurationError(f"{where}: target= names one input port, got {tgt_port!r}")
        if tgt_port not in tgt_subnet.model.input_ports:
            raise PortError(
                f"{where}: target '{tgt_port}' not among the input ports "
                f"{list(tgt_subnet.model.input_ports)}"
            )
        self.target_port = tgt_port

        coupling = Direct() if coupling is None else coupling
        if not isinstance(coupling, Coupling):
            raise TypeError(f"{where}: coupling must be a Coupling, got {type(coupling).__name__}")
        self.coupling = coupling
        self.ref_port = ref_port
        self.reference: PortSelection | None = None
        if coupling.needs_target:
            if ref_port is None:
                raise ConfigurationError(
                    f"{where}: {type(coupling).__name__} needs the target's own value, so "
                    "ref_port= must name one of the target's output ports"
                )
            self.reference = select.resolve(
                (ref_port,), "sum", tgt_subnet.model.output_ports, f"{where}: ref_port"
            )
        elif ref_port is not None:
            raise ConfigurationError(
                f"{where}: ref_port= is only for a coupling that needs the target's value, "
                f"and {type(coupling).__name__} does not"
            )

        if bridge is not None and bridge not in bridges.BRIDGES:
            raise ConfigurationError(
                f"{where}: unknown bridge '{bridge}'; available are {list(bridges.BRIDGES)}"
            )
        if window is not None and bridge != "mean":
            raise ConfigurationError(f"{where}: window= applies only to bridge='mean'")
        self.bridge = bridge
        # T_w; None is the default, the target's dt.
        self.window: Fraction | None = (
            None if window is None else as_time(window, f"{where}: window")
        )

        if max_nnz is not None:
            raise NotImplementedError(f"{where}: sparse connectivity is not supported yet")
        self.weights = _matrix(weights, "weights", shape, where, nonnegative=False)
        self.label = label
        self.source = src_subnet
        self.target = tgt_subnet
        self._resolve_delays(delays, lengths, velocity, max_delay, min_velocity, shape, where)

    def _resolve_delays(
        self,
        delays: ArrayLike | None,
        lengths: ArrayLike | None,
        velocity: float | None,
        max_delay: Time | None,
        min_velocity: float | None,
        shape: tuple[int, int],
        where: str,
    ) -> None:
        self.delays: np.ndarray | None = None  # ms
        self.lengths: np.ndarray | None = None  # mm
        self.velocity: float | None = None  # mm/ms
        declared = None if max_delay is None else float(as_time(max_delay, "max_delay"))

        if delays is not None and lengths is not None:
            raise ConfigurationError(f"{where}: give delays= or lengths= with velocity=, not both")
        if (lengths is None) != (velocity is None):
            raise ConfigurationError(f"{where}: lengths= and velocity= go together")
        if min_velocity is not None and lengths is None:
            raise ConfigurationError(f"{where}: min_velocity= goes with lengths= and velocity=")
        if min_velocity is not None and max_delay is not None:
            raise ConfigurationError(f"{where}: give max_delay= or min_velocity=, not both")

        if delays is None and lengths is None:
            if max_delay is not None:
                raise ConfigurationError(f"{where}: max_delay= is given without delays")
            self.max_delay = 0.0
            return

        if delays is not None:
            self.delays = _matrix(delays, "delays", shape, where, nonnegative=True)
            longest = float(self.delays.max())
            self.max_delay = longest if declared is None else declared
            if longest > self.max_delay:
                raise ConfigurationError(
                    f"{where}: a delay of {longest} ms exceeds max_delay = {self.max_delay} ms"
                )
            return

        assert lengths is not None
        self.lengths = _matrix(lengths, "lengths", shape, where, nonnegative=True)
        self.velocity = _positive(velocity, "velocity", where)
        longest = float(self.lengths.max()) / self.velocity
        if min_velocity is not None:
            slowest = _positive(min_velocity, "min_velocity", where)
            if self.velocity < slowest:
                raise ConfigurationError(
                    f"{where}: velocity = {self.velocity} mm/ms is below "
                    f"min_velocity = {slowest} mm/ms"
                )
            self.max_delay = float(self.lengths.max()) / slowest
        else:
            self.max_delay = longest if declared is None else declared
            if longest > self.max_delay:
                raise ConfigurationError(
                    f"{where}: velocity = {self.velocity} mm/ms gives delays up to {longest} ms, "
                    f"beyond max_delay = {self.max_delay} ms"
                )

    def __repr__(self) -> str:
        ports = self.source_ports[0] if len(self.source_ports) == 1 else list(self.source_ports)
        return (
            f"Connection({self.source.name}:{ports!r} -> {self.target.name}:{self.target_port!r}, "
            f"coupling={self.coupling!r})"
        )


def _matrix(
    value: ArrayLike, name: str, shape: tuple[int, int], where: str, *, nonnegative: bool
) -> np.ndarray:
    if scipy.sparse.issparse(value):
        raise NotImplementedError(f"{where}: sparse {name} are not supported yet")
    matrix = np.array(value, dtype=np.float64)
    if matrix.shape != shape:
        raise ConfigurationError(
            f"{where}: {name} has shape {matrix.shape}; expected (n_tgt, n_src) = {shape}"
        )
    if not np.all(np.isfinite(matrix)):
        raise ConfigurationError(f"{where}: {name} must be finite")
    if nonnegative and np.any(matrix < 0):
        raise ConfigurationError(f"{where}: {name} must be non-negative")
    matrix.flags.writeable = False
    return matrix


def _positive(value: float | None, name: str, where: str) -> float:
    array = np.asarray(value, dtype=np.float64)
    number = float(array) if array.ndim == 0 else math.nan
    if not (np.isfinite(number) and number > 0):
        raise ConfigurationError(f"{where}: {name} must be a positive number, got {value!r}")
    return number
