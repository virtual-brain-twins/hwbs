"""A monitor's `reduce_ports`: the pi^c of a connection, plus `'none'`.

The reduction acts across ports, never across nodes.
"""

from collections.abc import Sequence
from typing import Literal

from hwbs.connectivity.select import PortSelection, Reduction, apply, resolve
from hwbs.connectivity.select import normalize as _normalize
from hwbs.typing import PortName

type ReducePorts = Literal["none"] | Reduction
"""A monitor's `reduce_ports`: `'none'` keeps one channel per port; a `Reduction` combines
the ports into one channel."""

__all__ = ["PortSelection", "ReducePorts", "apply", "n_channels", "normalize", "resolve"]


def normalize(
    ports: PortName | Sequence[PortName], reduce_ports: ReducePorts
) -> tuple[tuple[PortName, ...], str | tuple[float, ...]]:
    return _normalize(ports, reduce_ports, allow_none=True)


def n_channels(ports: tuple[PortName, ...], reduce_ports: str | tuple[float, ...]) -> int:
    return len(ports) if reduce_ports == "none" else 1
