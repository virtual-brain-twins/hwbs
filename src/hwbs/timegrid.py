"""The time grid: milliseconds as exact fractions, base ticks and their multiples.

Every time the user supplies is converted here, once, to an exact `Fraction`, so that whether
one time is a multiple of another is decided exactly rather than within a tolerance. A float
is read as the decimal it looks like: `0.1` is `1/10`, not the binary
`0.1000000000000000055...`, against which `0.3` would fail to be a multiple.
"""

import math
from collections.abc import Iterable
from decimal import Decimal
from fractions import Fraction

import numpy as np

from hwbs.errors import ConfigurationError, RateError
from hwbs.typing import Array, Time


def as_time(value: Time, what: str, *, allow_zero: bool = False) -> Fraction:
    """Convert a user-supplied time in ms to an exact, non-negative `Fraction`.

    `what` names the quantity in error messages, e.g. `"dt of subnetwork 'cortex'"`.
    """
    if isinstance(value, bool):
        raise TypeError(f"{what} must be a number of ms, got {value!r}")
    if isinstance(value, Fraction):
        exact = value
    elif isinstance(value, int | np.integer):
        exact = Fraction(int(value))
    elif isinstance(value, Decimal):
        if not value.is_finite():
            raise ConfigurationError(f"{what} must be finite, got {value}")
        exact = Fraction(value)
    elif isinstance(value, float | np.floating):
        if not math.isfinite(value):
            raise ConfigurationError(f"{what} must be finite, got {value}")
        exact = Fraction(str(value))
    else:
        raise TypeError(f"{what} must be a number of ms, got {type(value).__name__}")

    if exact < 0 or (exact == 0 and not allow_zero):
        bound = "non-negative" if allow_zero else "positive"
        raise ConfigurationError(f"{what} must be {bound}, got {format_ms(exact)}")
    return exact


def format_ms(value: Fraction) -> str:
    """Render an exact time for a message: as a decimal where that is exact, else as p/q."""
    as_float = float(value)
    shown = repr(as_float) if Fraction(str(as_float)) == value else str(value)
    return f"{shown} ms"


def as_multiple(
    value: Fraction,
    unit: Fraction,
    what: str,
    unit_what: str,
    error: type[ConfigurationError] = RateError,
) -> int:
    """`value / unit` as an integer, or `error` naming both quantities if it is not one."""
    ratio = value / unit
    if ratio.denominator != 1:
        raise error(
            f"{what} = {format_ms(value)} is not an integer multiple of "
            f"{unit_what} = {format_ms(unit)}"
        )
    return ratio.numerator


def base_tick(dts: Iterable[Fraction]) -> Fraction:
    """The smallest step in the network, `dt_base`.

    Deliberately not the gcd: every step must be a multiple of the fastest one, which keeps the
    fastest subnetwork firing on every tick and never invents a tick on which nothing fires.
    """
    return min(dts)


def lcm(values: Iterable[int]) -> int:
    """Least common multiple: the superstep length, in base ticks."""
    return math.lcm(*values)


def grid_times(n: int, step: Fraction, offset: Fraction = Fraction(0)) -> np.ndarray:
    """`(k * step - offset)` for `k = 1 .. n`, as float64 ms, each correctly rounded.

    Accumulating `k * float(step)` would drift off the decimal grid (`3 * 0.1` is not `0.3`);
    scaling integers and dividing once keeps each label the float nearest its exact value.
    """
    k = np.arange(1, n + 1, dtype=np.int64)
    numerator = k * (step.numerator * offset.denominator) - offset.numerator * step.denominator
    return numerator / (step.denominator * offset.denominator)


def tick_time(clock: Array, dt_base: Fraction, dtype: np.dtype) -> Array:
    """`clock * dt_base` in ms, traced: the float nearest the exact time of `clock` base ticks.

    Scaling the integer first and dividing once rounds a single time, so that a grid time given
    as a decimal elsewhere -- an onset of `0.3` -- compares equal to it. Exact while
    `clock * numerator` fits the float's mantissa: 2^53 at float64, 2^24 at float32.
    """
    return (clock * dt_base.numerator).astype(dtype) / dt_base.denominator
