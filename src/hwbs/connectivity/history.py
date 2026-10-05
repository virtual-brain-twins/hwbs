"""Observable ring buffers, addressed by absolute sample index (design.md §4.4).

A subnetwork's buffer is `(horizon, n_nodes, d_o)`. The observable of its sample `s` -- the one
for tick `s * m` -- sits in slot `s mod horizon`, so the position of every entry follows from the
tick counter and nothing but the observables themselves is stored.
"""

import jax.numpy as jnp
from jax import lax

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
    result keeps: `(..., n_nodes, d_o)`."""
    samples = sample[..., None] - window + 1 + jnp.arange(window)
    return jnp.mean(buffer[samples % buffer.shape[0]], axis=-3)


def gather(
    buffer: Array,
    newest: Array,
    offsets: Array,
    selection: PortSelection,
    cols: Array | None = None,
) -> Array:
    """The delayed, pi_src-reduced source value of every (target, source) pair.

    One gather over a `(n_tgt, K)` index, the shape of the coupling kernel on both paths
    (design.md §4.8): dense is `K = n_src` with `cols` the identity, left implicit here.
    `offsets` counts samples back from `newest`; a scalar (every pair reads the same sample)
    broadcasts, and the result then has the shape of `cols`.
    """
    horizon, n_src = buffer.shape[:2]
    slots = (newest - offsets) % horizon
    if cols is None:
        cols = jnp.arange(n_src)
    assert selection.coefficients is not None, "a connection's pi_src is scalar-valued"
    terms = (
        c * buffer[slots, cols, i]
        for i, c in zip(selection.indices, selection.coefficients, strict=True)
    )
    total = next(terms)
    for term in terms:
        total = total + term
    return total
