"""`TimeSeries`: a stimulus given as samples, read at each step through a bridge.

The series is `K` samples `v_0 .. v_{K-1}`, sample `k` stamped `start + k dt`, and zero outside
them: the bridge reads the zero-extended series. As for a connection (modeling.md, §Bridging):

- `floor` returns the sample at or before `t`, so sample `k` holds on
  `[start + k dt, start + (k + 1) dt)`;
- `linear` interpolates between the samples around `t`, so the series ramps in from zero over
  the `dt` before `start`, and out to zero over the `dt` after its last sample;
- `mean` averages the `n_w = max(1, floor(window / dt))` samples ending at the `floor` one.

The signal is exogenous and known in advance, so unlike a connection's, these reads have no
causality to respect.

**Which sample a step reads is decided in integers.** The simulation clock counts base ticks of
`dt_base` since `t = 0`. With `L` the least common multiple of the denominators of `dt_base`,
`dt` and `start`, all three are integers in units of `1 / L` ms -- `A`, `S` and `T0`, reduced by
their common divisor -- and the read at clock `c` lies `r = c A - T0` units past `start`: the
floor sample is `r // S`, and the `linear` weight `(r mod S) / S`. No float rounding ever
chooses a sample.
"""

import math
from dataclasses import dataclass
from decimal import Decimal
from fractions import Fraction

import jax.numpy as jnp
import numpy as np

from hwbs import timegrid
from hwbs.errors import ConfigurationError, RateError
from hwbs.stimuli.base import Resolved, Stimulus, _broadcast
from hwbs.typing import Array, ArrayLike, PortName, Time

BRIDGES = ("floor", "linear", "mean")


@dataclass(frozen=True)
class SeriesRead:
    """The static half of a series' read: integer time units and the bridge."""

    A: int  # the base tick, in units of 1/L ms
    S: int  # the series' dt
    T0: int  # its start
    K: int  # samples
    bridge: str
    window: int  # n_w, in samples; 1 for every bridge but `mean`


class TimeSeries(Stimulus):
    """A stimulus given as samples in time.

    Outside its samples the series is zero, and between them it is read through `bridge`, with
    the meaning a connection gives it: `'floor'` holds each sample until the next, `'linear'`
    interpolates (ramping from and to zero over one `dt` at either end), `'mean'` averages the
    samples over `window`.

    The samples live in the simulation's parameters, on the device: `K x size` values for a
    per-node series. For a long recording, a coarse `dt` read through `'linear'` keeps that
    small.

    Args:
        port: The input port driven.
        values: `(K,)`, every node receiving the same series, or `(K, size)`, one column per
            node; in the units of the port. They can be overridden, with the same shape,
            through `simulate(parameters={name: {'values': ...}})`, and differentiated.
        dt: The sampling interval, ms. It must be a multiple of the subnetwork's time step, or
            the step a multiple of it.
        start: The time of the first sample, ms on the simulation clock; may be negative, in
            the warm-up.
        bridge: How a step between samples reads them: `'floor'`, `'linear'` or `'mean'`.
            Required unless `dt` equals the subnetwork's step, where it defaults to `'floor'`.
        window: The averaging window of `bridge='mean'`, ms; defaults to the subnetwork's step.
        weights: The weight of each node, a scalar or `(size,)`; zero leaves a node
            unstimulated.
        name: How `simulate(parameters=...)` refers to the stimulus, to override its values;
            without one, they keep the values given here. Unique in the network, among the
            names of its subnetworks and connections too.
    """

    def __init__(
        self,
        port: PortName,
        values: ArrayLike,
        *,
        dt: Time,
        start: Time = 0.0,
        bridge: str | None = None,
        window: Time | None = None,
        weights: ArrayLike = 1.0,
        name: str | None = None,
    ) -> None:
        super().__init__(port, weights=weights, name=name)
        array = np.array(values, dtype=np.float64)
        if array.ndim not in (1, 2) or array.shape[0] == 0:
            raise ConfigurationError(
                f"{self._label}: values has shape {array.shape}; expected (K,) or (K, size), K >= 1"
            )
        if not np.all(np.isfinite(array)):
            raise ConfigurationError(f"{self._label}: values must be finite")
        array.flags.writeable = False
        self._values = array
        self._dt = timegrid.as_time(dt, f"dt of {self._label}")
        self._start = _signed_time(start, f"start of {self._label}")
        if bridge is not None and bridge not in BRIDGES:
            raise ConfigurationError(
                f"{self._label}: unknown bridge '{bridge}'; a series is read with one of "
                f"{list(BRIDGES)}"
            )
        if window is not None and bridge != "mean":
            raise ConfigurationError(f"{self._label}: window= goes with bridge='mean'")
        self._bridge = bridge
        self._window = (
            None if window is None else timegrid.as_time(window, f"window of {self._label}")
        )

    @property
    def values(self) -> np.ndarray:
        """The samples, `(K,)` or `(K, size)`."""
        return self._values

    @property
    def dt(self) -> float:
        """The sampling interval in ms. Held exactly; this is its nearest float."""
        return float(self._dt)

    @property
    def start(self) -> float:
        """The time of the first sample in ms. Held exactly; this is its nearest float."""
        return float(self._start)

    def _resolve(self, size: int, dt: Fraction, where: str) -> Resolved:
        weights = _broadcast(self._weights, size, f"{where}: weights")
        if self._values.ndim == 2 and self._values.shape[1] != size:
            raise ConfigurationError(
                f"{where}: values has shape {self._values.shape}; expected (K,) or (K, {size})"
            )
        self._read_window(dt, where)
        return Resolved(weights=weights, theta={}, values=self._values)

    def _read_window(self, dt: Fraction, where: str) -> tuple[str, int]:
        """The bridge and `n_w` this series is read with by a subnetwork stepping at `dt`."""
        if self._dt != dt:
            if self._bridge is None:
                raise ConfigurationError(
                    f"{where}: the series is sampled every {timegrid.format_ms(self._dt)} and "
                    f"the subnetwork steps every {timegrid.format_ms(dt)}, so bridge= is "
                    "required"
                )
            ratio = self._dt / dt
            if ratio.denominator != 1 and ratio.numerator != 1:
                raise RateError(
                    f"{where}: dt = {timegrid.format_ms(self._dt)} of the series and the "
                    f"subnetwork's dt = {timegrid.format_ms(dt)} are not multiples of one another"
                )
        bridge = "floor" if self._bridge is None else self._bridge
        if bridge != "mean":
            return bridge, 1
        window = dt if self._window is None else self._window
        return bridge, max(1, math.floor(window / self._dt))

    def _read(self, dt: Fraction, dt_base: Fraction) -> SeriesRead:
        bridge, n_w = self._read_window(dt, repr(self))
        scale = math.lcm(dt_base.denominator, self._dt.denominator, self._start.denominator)
        A, S, T0 = (int(x * scale) for x in (dt_base, self._dt, self._start))
        common = math.gcd(A, S, T0)
        return SeriesRead(A // common, S // common, T0 // common, len(self._values), bridge, n_w)


def read(sr: SeriesRead, values: Array, clock: Array) -> Array:
    """The series at clock `clock` (base ticks since t = 0): `()` or `(size,)` per the values."""
    r = clock * sr.A - sr.T0
    k = r // sr.S  # the floor sample; floor division, so negative before the start
    if sr.bridge == "linear":
        weight = (r % sr.S).astype(values.dtype) / sr.S
        lower, upper = _samples(values, k + jnp.arange(2))
        return lower + weight * (upper - lower)
    if sr.bridge == "mean" and sr.window > 1:
        return jnp.mean(_samples(values, k - sr.window + 1 + jnp.arange(sr.window)), axis=0)
    return _samples(values, k[None])[0]


def _samples(values: Array, k: Array) -> Array:
    """Samples `k` of the zero-extended series, stacked on a leading axis."""
    inside = (k >= 0) & (k < values.shape[0])
    taken = values[jnp.clip(k, 0, values.shape[0] - 1)]
    mask = inside.reshape(inside.shape + (1,) * (values.ndim - 1))
    return jnp.where(mask, taken, jnp.zeros_like(taken))


def _signed_time(value: Time, what: str) -> Fraction:
    """A time that may be negative, exact as `timegrid.as_time` makes it."""
    numeric = int | float | Fraction | Decimal | np.integer | np.floating
    if isinstance(value, numeric) and not isinstance(value, bool) and value < 0:
        return -timegrid.as_time(-value, what)
    return timegrid.as_time(value, what, allow_zero=True)
