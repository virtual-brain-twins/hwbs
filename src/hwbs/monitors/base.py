"""The monitor base.

A monitor is a pipeline over a subnetwork's observables: reduce over ports, optionally apply a
stateful transform, average over time, emit. What is declared here is the part every monitor
shares, and the runtime state a monitor carries in `SimState`. The kinds differ only in their
defaults and in the stateful stage, so they all resolve to one averaging path.
"""

from collections.abc import Sequence
from dataclasses import dataclass
from fractions import Fraction
from typing import Literal, Protocol

import jax
import numpy as np

from hwbs.errors import ConfigurationError
from hwbs.monitors import select
from hwbs.monitors.select import ReducePorts
from hwbs.timegrid import as_time
from hwbs.typing import Array, PortName, Time

type Align = Literal["causal", "center"] | Time
"""Where a monitor's averaging window sits relative to the sample's label: `'causal'` ends it
there, `'center'` centres it, and a `Time` is an explicit lookahead within `[0, window]`."""


class Transform(Protocol):
    """The stateful stage of a monitor, between the port reduction and the temporal average,
    as it sits in the static plan: hashable, and carrying its own arithmetic."""

    def rest(self, shape: tuple[int, ...], dtype: np.dtype) -> Array:
        """The state before the first step, for reduced samples of `shape`."""
        ...

    def advance(self, state: Array, u: Array) -> Array:
        """The state one step of the monitored subnetwork on, driven by the reduced sample."""
        ...

    def signal(self, state: Array) -> Array:
        """What the state passes on to the temporal average, shaped like the reduced sample."""
        ...


class Monitor:
    """The base of every monitor: reduce the observables over ports, optionally pass them
    through a stateful stage, average over `window`, emit every `dt`.

    Not instantiated itself; `Raw`, `Subsample`, `TemporalAverage` and `Bold` are its kinds,
    and their arguments are those of `TemporalAverage`. As attributes, `dt` and `window` of
    None mean one step of the monitored subnetwork.
    """

    def __init__(
        self,
        ports: PortName | Sequence[PortName],
        dt: Time | None,
        window: Time | None = None,
        align: Align = "causal",
        reduce_ports: ReducePorts = "none",
    ) -> None:
        if type(self) is Monitor:
            raise TypeError(
                "Monitor is the base class; use Raw, Subsample, TemporalAverage or Bold"
            )
        self.ports, self.reduce_ports = select.normalize(ports, reduce_ports)
        if dt is not None:
            as_time(dt, "monitor dt")
        if window is not None:
            as_time(window, "monitor window")
        if isinstance(align, str):
            if align not in ("causal", "center"):
                raise ConfigurationError(
                    f"align must be 'causal', 'center' or a time, got '{align}'"
                )
        else:
            as_time(align, "monitor align", allow_zero=True)
        self.dt = dt
        self.window = dt if window is None else window
        self.align = align

    @property
    def n_channels(self) -> int:
        return select.n_channels(self.ports, self.reduce_ports)

    def _transform(self, step: Fraction) -> Transform | None:
        """The stateful stage at the monitored subnetwork's `step`, ms; None for none."""
        return None

    def __repr__(self) -> str:
        return (
            f"{type(self).__name__}(ports={list(self.ports)}, dt={self.dt}, "
            f"window={self.window}, align={self.align!r}, reduce_ports={self.reduce_ports!r})"
        )


@jax.tree_util.register_dataclass
@dataclass(frozen=True)
class MonitorState:
    """What one monitor carries from step to step."""

    # The n_window newest samples, addressed by absolute sample index like the history; None
    # for a monitor whose windows tile the run, which accumulates into its output instead.
    ring: Array | None  # (n_window, n_nodes, n_channels)
    # The state of the stateful transform, for a monitor that has one (Bold).
    transform: Array | None  # (n_nodes, n_channels, ...)
