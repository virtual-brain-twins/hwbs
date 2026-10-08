"""The monitor protocol (design.md §4.6).

A monitor is a pipeline over a subnetwork's observables: reduce over ports, optionally apply a
stateful transform, average over time, emit. What is declared here is the part every monitor
shares, and the runtime state a monitor carries in `SimState`.
"""

from dataclasses import dataclass
from typing import Protocol

import jax
import numpy as np

from hwbs.monitors.select import ReducePorts
from hwbs.typing import Array, PortName, Time


class Monitor(Protocol):
    ports: tuple[PortName, ...]
    reduce_ports: ReducePorts
    # Emit interval and averaging window, ms. None means one step of the monitored subnetwork.
    dt: Time | None
    window: Time | None

    @property
    def n_channels(self) -> int: ...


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


@jax.tree_util.register_dataclass
@dataclass(frozen=True)
class MonitorState:
    """What one monitor carries from step to step."""

    # The n_window newest samples, addressed by absolute sample index like the history; None
    # for a monitor whose windows tile the run, which accumulates into its output instead.
    ring: Array | None  # (n_window, n_nodes, n_channels)
    # The state of the stateful transform, for a monitor that has one (Bold).
    transform: Array | None  # (n_nodes, n_channels, ...)
