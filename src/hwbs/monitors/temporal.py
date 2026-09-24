"""Temporal averaging monitors.

`TemporalAverage` is the one averaging path; `Raw` is a constructor setting its defaults
(`dt = window = Delta`), not a class of its own (design.md §4.6).
"""

from collections.abc import Sequence
from typing import Literal

from jax import lax

from hwbs.errors import ConfigurationError
from hwbs.monitors import select
from hwbs.monitors.select import PortSelection, ReducePorts
from hwbs.timegrid import as_time
from hwbs.typing import Array, PortName, Time

type Align = Literal["causal", "center"] | Time


class TemporalAverage:
    """Mean of the reduced observables over `window`, emitted every `dt` ms.

    `dt` of `None` is one step of the monitored subnetwork, whatever that turns out to be;
    `window` of `None` is `dt`.
    """

    def __init__(
        self,
        ports: PortName | Sequence[PortName],
        dt: Time | None,
        window: Time | None = None,
        align: Align = "causal",
        reduce_ports: ReducePorts = "none",
    ) -> None:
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
        self.window = window
        self.align = align

    @property
    def n_channels(self) -> int:
        return select.n_channels(self.ports, self.reduce_ports)

    @property
    def is_raw(self) -> bool:
        """Every step, unaveraged: the only configuration the runtime supports so far."""
        return self.dt is None and self.window is None and self.align == "causal"

    def __repr__(self) -> str:
        return (
            f"TemporalAverage(ports={list(self.ports)}, dt={self.dt}, window={self.window}, "
            f"align={self.align!r}, reduce_ports={self.reduce_ports!r})"
        )


def Raw(
    ports: PortName | Sequence[PortName], reduce_ports: ReducePorts = "none"
) -> TemporalAverage:
    """Every sample of the monitored subnetwork, unaveraged."""
    return TemporalAverage(ports, dt=None, reduce_ports=reduce_ports)


def record_sample(selection: PortSelection, out: Array, k: Array, y: Array) -> Array:
    """Write the reduced observables of step `k` into row `k` of a raw monitor's output."""
    return lax.dynamic_update_index_in_dim(out, select.apply(selection, y), k, axis=0)
