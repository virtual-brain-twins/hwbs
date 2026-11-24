"""Edge-list connectivity: canonicalization, the fan-in layout, padding (design.md §4.8).

A sparse `W^c` is held on the host as its **edges** in canonical order -- by target row, then by
source column, duplicates summed, nothing pruned -- which is the order of a canonical CSR
matrix's `.data`. An explicitly stored zero is an edge of weight zero: the stored pattern is the
connection, so a weight can be swept up from zero without changing a shape.

The runtime holds a connection in the fan-in-major layout: `(n_tgt, K)`, row `i` listing the
edges arriving at target node `i` in canonical order, padded out to the fan-in width `K` with
zero-weight edges from source node 0 at zero delay. Dense is the case `K = n_src` with the
columns left implicit, and the coupling kernel is the same gather either way.

What the layout trades:

- **No scatter.** An edge list with `segment_sum` would pack tighter. It would also need a
  scatter-add, which is slower on GPU, and the order of the sum would then depend on the runtime
  rather than on the layout.
- **Hubs pad.** One target with a large fan-in widens every row, so `configure()` warns past a
  padding ratio of `PADDING_WARNING`. A hybrid layout, fan-in-major up to some `K_0` plus an edge
  list for the overflow, would add a second gather. It is not built until a real connectome
  shows it is needed.
- **The bound is on `K`, not on `nnz`.** `K` is what the layout specializes on. A pattern with
  no more edges than the configured one still does not fit if one of its rows is wider.
- **Gradients live on the support.** No gradient exists off the pattern, which is right for a
  fixed connectome. Learning a connectome from scratch takes a dense matrix.

Nothing switches between the dense and sparse paths: the type of the matrix given decides.
Choosing by density would make performance unpredictable from the script. Because the two
paths sum in different orders, it would also make results depend on where a threshold sat.

Grouping edges by delay into one sparse product per delay is not done. The groups depend on the
delays, which are dynamic.
"""

from dataclasses import dataclass
from functools import cached_property

import jax.numpy as jnp
import numpy as np
import scipy.sparse

from hwbs.errors import ConfigurationError
from hwbs.typing import Array, ArrayLike

# Padding ratio n_tgt K / nnz past which configure() warns: a hub against a sparse mean.
PADDING_WARNING = 10.0


@dataclass(frozen=True, eq=False)
class Edges:
    """A sparse matrix in canonical order: edge `e` is `values[e]` at `[rows[e], cols[e]]`."""

    rows: np.ndarray  # (nnz,) ascending
    cols: np.ndarray  # (nnz,) ascending within a row
    values: np.ndarray  # (nnz,) float64
    shape: tuple[int, int]

    @property
    def nnz(self) -> int:
        return len(self.values)

    @cached_property
    def fan_in(self) -> np.ndarray:
        """Edges arriving at each target node, `(n_tgt,)`."""
        return np.bincount(self.rows, minlength=self.shape[0])

    @property
    def width(self) -> int:
        """The widest row: the smallest fan-in width the pattern fits."""
        return int(self.fan_in.max(initial=0))

    @cached_property
    def keys(self) -> np.ndarray:
        """Each edge as one ascending integer, `row * n_src + col`."""
        return self.rows * self.shape[1] + self.cols


def canonical(
    matrix: object, shape: tuple[int, int], name: str, where: str, *, nonnegative: bool
) -> Edges:
    """A scipy sparse matrix as its edges: sorted, duplicates summed, stored zeros kept."""
    coo = scipy.sparse.coo_array(matrix)
    if coo.shape != shape:
        raise ConfigurationError(
            f"{where}: {name} has shape {coo.shape}; expected (n_tgt, n_src) = {shape}"
        )
    rows = np.asarray(coo.row, dtype=np.int64)
    cols = np.asarray(coo.col, dtype=np.int64)
    values = np.asarray(coo.data, dtype=np.float64)
    if not np.all(np.isfinite(values)):
        raise ConfigurationError(f"{where}: {name} must be finite")
    if nonnegative and np.any(values < 0):
        raise ConfigurationError(f"{where}: {name} must be non-negative")
    # Sorting by value as well puts duplicates in an order independent of how the triples were
    # given, so their sum -- and with it the whole connection -- is too.
    order = np.lexsort((values, cols, rows))
    rows, cols, values = rows[order], cols[order], values[order]
    first = np.ones(len(rows), dtype=bool)
    first[1:] = (rows[1:] != rows[:-1]) | (cols[1:] != cols[:-1])
    starts = np.flatnonzero(first)
    if len(starts) < len(values):
        values = np.add.reduceat(values, starts)
        rows, cols = rows[starts], cols[starts]
    for array in (rows, cols, values):
        array.flags.writeable = False
    return Edges(rows, cols, values, shape)


def on_support(given: "np.ndarray | Edges", support: Edges, name: str, where: str) -> np.ndarray:
    """A matrix read at the edges of `support`, `(nnz,)` in its order.

    A dense matrix is read where the support has an entry. A sparse one must have an entry
    wherever the support does -- a missing one is an error, not an implied zero delay.
    """
    if isinstance(given, np.ndarray):
        return given[support.rows, support.cols]
    found = np.minimum(np.searchsorted(given.keys, support.keys), max(given.nnz - 1, 0))
    present = given.keys[found] == support.keys if given.nnz else np.zeros(support.nnz, bool)
    if not np.all(present):
        e = int(np.argmin(present))
        raise ConfigurationError(
            f"{where}: {name} has no entry for the edge of the weights from source node "
            f"{support.cols[e]} to target node {support.rows[e]}; a sparse {name} must store "
            "every edge the weights do"
        )
    return given.values[found]


@dataclass(frozen=True, eq=False)
class Layout:
    """Where each slot of the `(n_tgt, K)` layout comes from."""

    edge: np.ndarray  # (n_tgt, K): the edge in the slot, or nnz for padding
    cols: np.ndarray  # (n_tgt, K): its source node, 0 for padding

    def place(self, values: ArrayLike) -> Array:
        """Per-edge values, `(nnz,)`, into the layout, zero in the padding. May be traced."""
        values = jnp.asarray(values)
        padded = jnp.concatenate([values, jnp.zeros((1,), dtype=values.dtype)])
        return padded[self.edge]

    def place_host(self, values: np.ndarray) -> np.ndarray:
        """`place`, in NumPy at the values' own precision: for what the plan holds."""
        return np.concatenate([values, np.zeros((1,), dtype=values.dtype)])[self.edge]


def layout(support: Edges, width: int) -> Layout:
    """The fan-in-major layout of `support` at fan-in width `width`, on the host."""
    assert width >= support.width
    n_tgt = support.shape[0]
    starts = np.concatenate([[0], np.cumsum(support.fan_in)[:-1]])
    slot = np.arange(support.nnz) - starts[support.rows]
    edge = np.full((n_tgt, width), support.nnz, dtype=np.int64)
    edge[support.rows, slot] = np.arange(support.nnz)
    cols = np.zeros((n_tgt, width), dtype=np.int32)
    cols[support.rows, slot] = support.cols
    return Layout(edge, cols)


def fits(support: Edges, width: int, label: str, where: str) -> None:
    """Reject a pattern too wide for the layout `jit` was specialized on."""
    if support.width > width:
        i = int(np.argmax(support.fan_in))
        raise ConfigurationError(
            f"{where}: target node {i} has {support.width} incoming edges, beyond the fan-in "
            f"width {width} of {label}; declare max_fan_in= on the connection to reach further"
        )


def padding(support: Edges, width: int, declared: bool) -> str | None:
    """A description of the layout's padding when it passes `PADDING_WARNING`, else None."""
    n_tgt = support.shape[0]
    if support.nnz == 0 or n_tgt * width <= PADDING_WARNING * support.nnz:
        return None
    ratio = n_tgt * width / support.nnz
    i = int(np.argmax(support.fan_in))
    cause = (
        f"the declared max_fan_in = {width}, against a widest row of {support.width}"
        if declared
        else f"target node {i}, whose fan-in of {width} sets K"
    )
    return (
        f"the sparse layout pads {support.nnz} edges to {n_tgt} x {width} slots, "
        f"{ratio:.1f} times as many, because of {cause}; the gather pays for the padding"
    )
