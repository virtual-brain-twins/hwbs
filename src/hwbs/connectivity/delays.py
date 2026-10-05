"""Delays: milliseconds to base ticks, and the history horizon they need (design.md §4.4).

A delay is the one time that stays a float, because it need not land on a grid point. But a
delay the user *means* to land on one -- `0.07` ms against a `0.01` ms tick -- must, or a floor
read goes one sample too far back: `0.07 * 100` is `7.000000000000001`. Converting through the
exact `Fraction` of the tick is not enough on its own, since the float `0.07` is already off the
decimal. So a tick count within a few ulp of an integer is taken to be that integer: the float is
read as the decimal it looks like, as `timegrid` reads a time step, to within its own rounding.
The same rule applies on the host (`delays=`) and in the prologue (`lengths=` / `velocity=`).
"""

import math
from fractions import Fraction

import jax.numpy as jnp
import numpy as np
from jax import lax

from hwbs.typing import Array

# How close to an integer, in ulp of the tick count, a delay must be to be read as on the grid.
# Loose enough for a decimal delay converted in a couple of roundings, at float32 too; far
# tighter than any delay meant to be off the grid.
SNAP_ULPS = 16


def to_ticks(delays_ms: np.ndarray, dt_base: Fraction) -> np.ndarray:
    """Delays in ms -> base ticks, float64, on the host."""
    ticks = np.asarray(delays_ms, dtype=np.float64) * dt_base.denominator / dt_base.numerator
    nearest = np.rint(ticks)
    tolerance = SNAP_ULPS * np.finfo(np.float64).eps * np.maximum(np.abs(ticks), 1.0)
    return np.where(np.abs(ticks - nearest) <= tolerance, nearest, ticks)


def snap(ticks: Array) -> Array:
    """`to_ticks`' rule for traced delays, at their own precision.

    The correction is a constant as far as differentiation is concerned: snapping moves a value
    by a few ulp, and must not zero the derivative of the delay it moves.
    """
    nearest = jnp.rint(ticks)
    tolerance = SNAP_ULPS * jnp.finfo(ticks.dtype).eps * jnp.maximum(jnp.abs(ticks), 1.0)
    correction = jnp.where(jnp.abs(ticks - nearest) <= tolerance, nearest - ticks, 0.0)
    return ticks + lax.stop_gradient(correction)


def horizon(max_delay_ticks: float, source_ticks: int, window: int = 0) -> int:
    """History entries a source needs, counted in its own samples.

    `ceil(max_delay / Delta)` reaches the oldest sample a floor read can ask for; one more
    entry for the look-ahead a slower source holds, and one of margin so a write never lands on
    the oldest entry still needed. A `mean` bridge adds its window `n_w`: the windowed means it
    reads are derived from the history, the oldest of them from `n_w - 1` samples further back.
    """
    return math.ceil(max_delay_ticks / source_ticks) + window + 2
