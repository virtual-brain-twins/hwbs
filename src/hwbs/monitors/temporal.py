"""Temporal averaging monitors (design.md §4.6).

`TemporalAverage` is the one averaging path; `Raw` and `Subsample` are constructors setting its
defaults (`dt = window = Delta`, and `window = Delta` at a coarser `dt`), not classes of their
own.

The sample labelled `t` averages the reduced observables over `(t - T_mon + T+, t + T+]`. It is
computed on the step `c = t + T+` that completes that window, from the `n_window` newest samples,
and only *labelled* `t`: a lookahead defers nothing, it moves labels.
"""

from collections.abc import Sequence
from fractions import Fraction
from typing import TYPE_CHECKING, Literal

import jax.numpy as jnp
from jax import lax

from hwbs.errors import ConfigurationError, RateError
from hwbs.monitors import select
from hwbs.monitors.base import MonitorState
from hwbs.monitors.select import ReducePorts
from hwbs.timegrid import as_multiple, as_time, format_ms
from hwbs.typing import Array, PortName, Time

if TYPE_CHECKING:
    from hwbs.network.plan import MonitorPlan

type Align = Literal["causal", "center"] | Time


class TemporalAverage:
    """Mean of the reduced observables over `window` ms, emitted every `dt` ms.

    A run of `T` ms yields `T / dt` samples, `(n_samples, n_nodes, n_channels)`. The sample
    labelled `t` is the mean over `(t - window + ahead, t + ahead]`, `ahead` being the
    lookahead `align` sets. A lookahead only moves the labels, which may then start below zero;
    the simulation never runs past `T`.

    Args:
        ports: The output port(s) recorded.
        dt: The emit interval, ms.
        window: The averaging window, ms; defaults to `dt`. Windows may overlap.
        align: Where the window sits relative to the label: `'causal'` ends it there,
            `'center'` centres it (half a step into the past for an even number of steps), and
            a time in ms is an explicit lookahead within `[0, window]`.
        reduce_ports: How the ports combine into channels: `'none'` keeps one channel per
            port; `'sum'`, `'mean'` or a sequence of coefficients gives one channel.

    `dt`, `window` and the lookahead must be multiples of the monitored subnetwork's step. As
    attributes, `dt` and `window` of `None` mean one step.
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
        self.window = dt if window is None else window
        self.align = align

    @property
    def n_channels(self) -> int:
        return select.n_channels(self.ports, self.reduce_ports)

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


def Subsample(
    ports: PortName | Sequence[PortName], dt: Time, reduce_ports: ReducePorts = "none"
) -> TemporalAverage:
    """One instantaneous sample every `dt` ms: a window of one step."""
    monitor = TemporalAverage(ports, dt=dt, reduce_ports=reduce_ports)
    monitor.window = None
    return monitor


def resolve_timing(
    monitor: TemporalAverage, step: Fraction, where: str
) -> tuple[Fraction, int, int, int]:
    """`(dt, n_dt, n_window, n_ahead)`: the emit interval in ms, then the emit interval, the
    window and the lookahead counted in steps of the monitored subnetwork."""
    unit = "the subnetwork dt"
    dt = step if monitor.dt is None else as_time(monitor.dt, f"dt of {where}")
    n_dt = as_multiple(dt, step, f"dt of {where}", unit)
    window = step if monitor.window is None else as_time(monitor.window, f"window of {where}")
    n_window = as_multiple(window, step, f"window of {where}", unit)

    match monitor.align:
        case "causal":
            n_ahead = 0
        case "center":
            n_ahead = (n_window - 1) // 2
        case str():
            raise AssertionError(f"unvalidated align {monitor.align!r}")
        case ahead:
            lookahead = as_time(ahead, f"align of {where}", allow_zero=True)
            n_ahead = as_multiple(lookahead, step, f"align of {where}", unit)
            if n_ahead > n_window:
                raise RateError(
                    f"align of {where} = {format_ms(lookahead)} looks further ahead than its "
                    f"window = {format_ms(window)}"
                )
    return dt, n_dt, n_window, n_ahead


def initial_state(mp: "MonitorPlan", y: Array) -> MonitorState:
    """The monitor before the first step. Its ring holds the initial observable, repeated --
    the system is taken to have rested there, as for the history -- passed through the
    transform at rest, which starts from its own rest state."""
    reduced = select.apply(mp.selection, y)
    transform = None
    if mp.transform is not None:
        transform = mp.transform.rest(reduced.shape, reduced.dtype)
        reduced = mp.transform.signal(transform)
    ring = None
    if not mp.accumulates:
        ring = jnp.broadcast_to(reduced, (mp.n_window, *reduced.shape))
    return MonitorState(ring=ring, transform=transform)


def feed(
    mp: "MonitorPlan",
    state: MonitorState,
    out: Array | None,
    sample: Array,
    k: Array,
    y: Array,
) -> tuple[MonitorState, Array | None]:
    """Take the observables `y` of one step into a monitor.

    `sample` is the absolute index of that step's sample, which places it in the ring; `k` is
    its index within the recorded run, from 0, which places it in `out`. Without `out` (a
    warm-up) the monitor's state is kept current and nothing is emitted.

    A window equal to `dt` and not looking ahead sees every sample exactly once, and only
    samples of its own run, so it accumulates into its output row directly and keeps no ring:
    `finish` divides. Every other monitor keeps its `n_window` newest samples in a ring and
    averages them when a window completes.
    """
    s = select.apply(mp.selection, y)
    transform = state.transform
    if mp.transform is not None:
        assert transform is not None
        transform = mp.transform.advance(transform, s)
        s = mp.transform.signal(transform)
    ring = state.ring
    if ring is not None:
        ring = lax.dynamic_update_index_in_dim(ring, s, sample % mp.n_window, axis=0)
    state = MonitorState(ring=ring, transform=transform)
    if out is None:
        return state, None

    row = k // mp.n_dt
    if ring is None:
        total = lax.dynamic_index_in_dim(out, row, axis=0, keepdims=False) + s
        return state, lax.dynamic_update_index_in_dim(out, total, row, axis=0)

    # Every step of a window writes its row, and the step completing it writes last, so only
    # that one needs the average.
    if mp.n_dt == 1:
        value = jnp.mean(ring, axis=0)
    else:
        completes = (k + 1) % mp.n_dt == 0
        value = lax.cond(completes, lambda: jnp.mean(ring, axis=0), lambda: s)
    return state, lax.dynamic_update_index_in_dim(out, value, row, axis=0)


def finish(mp: "MonitorPlan", out: Array) -> Array:
    """Turn a recorded output into means, once the run is over."""
    if mp.accumulates and mp.n_window > 1:
        return out / mp.n_window
    return out
