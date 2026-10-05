"""Bridges: how a delayed read lands on the source's own grid (design.md §4.4).

A reader at tick `n` wants the source at `n - tau`, which in the source's own samples is
`q = (n - tau) / m`. The source's newest sample is `ceil(n / m)`: a slower source has already
written the endpoint of the step it is in. With `n = a m + r`, `q = a + v` for
`v = (r - tau) / m`, and the newest sample is `a + [r > 0]`. A bridge rounds `v` to an integer
`b`, reading sample `a + b`; the offset back from the newest is `[r > 0] - b`, a function of the
phase `r = n mod m` and not of `n` -- which is why it can be computed once per call.

`ticks` is tau in base ticks, snapped; `phase` is `r`. The functions take NumPy arrays (the
static delays of `ceil` and `nearest`, on the host) or JAX arrays (everything else, in the
prologue) and answer in kind.
"""

from typing import Any, NamedTuple, overload

import jax.numpy as jnp
import numpy as np

from hwbs.typing import Array

BRIDGES = ("floor", "ceil", "nearest", "linear", "mean")
# Bridges that may round a read up, past the reader's own tick. Whether they do depends on the
# delay, so theirs are fixed at configure time, where it can be checked.
STATIC = ("ceil", "nearest")


class Read[A: (Array, np.ndarray)](NamedTuple):
    """Where each (target, source) pair reads, as samples back from the source's newest.

    `linear` reads two samples and weighs them, `(1 - weight) y[offsets] + weight y[upper]`;
    every other bridge reads `offsets` alone.
    """

    offsets: A
    upper: A | None = None
    weight: A | None = None


@overload
def read(bridge: str, ticks: Array, source_ticks: int, phase: int) -> Read[Array]: ...
@overload
def read(bridge: str, ticks: np.ndarray, source_ticks: int, phase: int) -> Read[np.ndarray]: ...
def read(bridge: str, ticks: Any, source_ticks: int, phase: int) -> Read[Any]:
    """The read of `bridge` at `phase`, for delays `ticks`."""
    xp: Any = np if isinstance(ticks, np.ndarray) else jnp
    r = phase % source_ticks
    ahead = 1 if r else 0
    v = (r - ticks) / source_ticks
    match bridge:
        case "floor" | "mean":
            # `mean` reads its windowed-mean signal at the floor index.
            back = xp.floor(v)
        case "ceil":
            back = xp.ceil(v)
        case "nearest":
            # Ties go to the earlier sample.
            back = xp.ceil(v - 0.5)
        case "linear":
            back = xp.floor(v)
            lower = (ahead - back).astype(xp.int32)
            # When the read lands on a sample, its weight is zero and the upper sample would be
            # one not yet written; any written one does, and the newest always is.
            upper = xp.maximum(lower - 1, 0)
            return Read(lower, upper, v - back)
        case _:
            raise AssertionError(f"unknown bridge {bridge!r}")
    return Read((ahead - back).astype(xp.int32))


def floor_offsets(ticks: Array, source_ticks: int, phase: int) -> Array:
    """How many samples back from the source's newest each read lands, under `floor`."""
    return read("floor", ticks, source_ticks, phase).offsets


def is_causal(read: Read[np.ndarray], phase: int) -> np.ndarray:
    """Whether each pair reads a sample stamped at or before the reader's own tick.

    Sample `a + b` belongs to tick `(a + b) m`, at or before `n = a m + r` exactly when
    `b <= 0`, that is, when the offset is at least `[r > 0]`. Holds by construction for every
    bridge but `ceil` and `nearest`; `linear` reads one sample ahead, and weighs it so that what
    it returns is stamped `n - tau`.
    """
    return read.offsets >= (1 if phase else 0)
