"""Bridges: how a delayed read lands on the source's own grid (design.md §4.4).

Only `floor` is implemented so far -- the default at equal rates, and the only bridge that a
single-rate network needs.
"""

import jax.numpy as jnp

from hwbs.typing import Array

BRIDGES = ("floor", "ceil", "nearest", "linear", "mean")
IMPLEMENTED = ("floor",)


def floor_offsets(ticks: Array, source_ticks: int, phase: int) -> Array:
    """How many samples back from the source's newest each read lands, under `floor`.

    A reader at tick `n` wants the source at `n - tau`, which in the source's own samples is
    `q = (n - tau) / m`; `floor` reads sample `floor(q)`. The source's newest sample is
    `ceil(n / m)`: a slower source has already written the endpoint of the step it is in. With
    `n = a m + r`, the offset between the two is `[r > 0] - floor((r - tau) / m)`, a function of
    the phase `r = n mod m` and not of `n` -- which is why it can be computed once per call.

    `ticks` is tau in base ticks, snapped; `phase` is `r`.
    """
    ahead = 1 if phase % source_ticks else 0
    back = jnp.floor((phase % source_ticks - ticks) / source_ticks)
    return (ahead - back).astype(jnp.int32)
