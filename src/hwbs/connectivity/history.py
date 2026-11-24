"""Observable ring buffers, addressed by absolute sample index (design.md §4.4).

A subnetwork's buffer is `(horizon, n_nodes, d_y)`. The observable of its sample `s` -- the one
for tick `s * m` -- sits in slot `s mod horizon`, so the position of every entry follows from the
tick counter and nothing but the observables themselves is stored. The buffers connections read
are derived from it, `(horizon, n_nodes)`, and addressed the same way.

`horizon = ceil(max_delay / dt) + n_w + 2` samples of the subnetwork's own: `n_w` for the
widest averaging window, one entry for the look-ahead a slower source writes, and one of margin
so that a write never lands on the oldest entry still needed. `max_delay` is taken over the
support of the connections sourcing it, so a long tract that carries no weight sizes nothing.

A derived buffer is `pi_src` of the history's mean over `n_w` samples, kept per (`pi_src`,
`n_w`) and shared by the connections that agree on both. `n_w = 1` is the plain reduced history,
which every bridge but `mean` reads. Reducing once per source step moves `d_y` times less data
through the gather. Averaging once per source step avoids an `(n_tgt, n_src, n_w)` gather per
connection.

The delayed read is a gather, not a matrix product: every entry reads the buffer at a
different tick, so the weights cannot be contracted against any single slice.
"""

import jax.numpy as jnp
from jax import lax

from hwbs.connectivity import select
from hwbs.connectivity.select import PortSelection
from hwbs.typing import Array


def newest_sample(tick: Array, source_ticks: int) -> Array:
    """Index of the newest sample a source holds at `tick`: `ceil(tick / m)`."""
    return -((-tick) // source_ticks)


def write(buffer: Array, sample: Array, y: Array) -> Array:
    """Store `y`, the observables of sample `sample`, in its slot."""
    return lax.dynamic_update_index_in_dim(buffer, y, sample % buffer.shape[0], axis=0)


def window_mean(buffer: Array, sample: Array, window: int) -> Array:
    """The mean of samples `sample - window + 1 .. sample`, the half-open window `mean` reads
    as sample `sample` (modeling.md, §Bridging). `sample` may carry leading axes, which the
    result keeps: `(..., n_nodes, d_y)`."""
    samples = sample[..., None] - window + 1 + jnp.arange(window)
    return jnp.mean(buffer[samples % buffer.shape[0]], axis=-3)


def derive(buffer: Array, sample: Array, window: int, selection: PortSelection) -> Array:
    """Sample `sample` of a derived buffer: pi_src of the history's mean over `window` samples
    ending at `sample`, `(..., n_nodes)`. Reducing once per source step, ahead of every read,
    is what lets the gather move one value per node rather than `d_y` (design.md §4.8); pi is
    linear, so it commutes with the mean and with any bridge."""
    y = buffer[sample % buffer.shape[0]] if window == 1 else window_mean(buffer, sample, window)
    return select.reduce(selection, y)


def gather(buffer: Array, newest: Array, offsets: Array, cols: Array | None = None) -> Array:
    """The delayed source value of every (target, source) pair, from a derived buffer
    `(horizon, n_src)`.

    One gather over a `(n_tgt, K)` index, the shape of the coupling kernel on both paths
    (design.md §4.8): dense is `K = n_src` with `cols` the identity, left implicit here.
    `offsets` counts samples back from `newest`; a scalar (every pair reads the same sample)
    broadcasts, and the result then has the shape of `cols`.
    """
    horizon, n_src = buffer.shape
    slots = (newest - offsets) % horizon
    if cols is None:
        cols = jnp.arange(n_src)
    return buffer[slots, cols]
