"""The monitor protocol (design.md §4.6).

A monitor is a pipeline over a subnetwork's observables: reduce over ports, optionally apply a
stateful transform, average over time, emit. What is declared here is the part every monitor
shares; the runtime state that a stateful monitor (BOLD) carries joins the protocol with it.
"""

from typing import Protocol

from hwbs.monitors.select import ReducePorts
from hwbs.typing import PortName, Time


class Monitor(Protocol):
    ports: tuple[PortName, ...]
    reduce_ports: ReducePorts
    # Emit interval and averaging window, ms. None means one step of the monitored subnetwork.
    dt: Time | None
    window: Time | None

    @property
    def n_channels(self) -> int: ...
