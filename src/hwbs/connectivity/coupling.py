"""Couplings: h^c_pre, the presynaptic transformation of one connection (design.md §4.3).

`h^m_post` is deliberately not here: it belongs to the input port, not to a connection.
"""

from dataclasses import dataclass
from typing import Protocol, runtime_checkable

from hwbs.typing import Array


@runtime_checkable
class Coupling(Protocol):
    """h^c_pre(src, tgt), applied elementwise.

    `src` is the delayed, pi_src-reduced source value of every (target, source) pair,
    `(n_tgt, K)`; `tgt` is pi_tgt of the target's own current observables, `(n_tgt, 1)`, for a
    coupling that `needs_target`, and `None` otherwise. The result is `(n_tgt, K)`: the weights
    multiply it and the sum over sources follows.

    A coupling ends up in the static plan of the jitted simulation, so it must be hashable; a
    frozen dataclass is the natural spelling.
    """

    @property
    def needs_target(self) -> bool:
        """Whether `pre` reads the target's own value, named by the connection's `ref_port`."""
        ...

    def pre(self, src: Array, tgt: Array | None) -> Array: ...


@dataclass(frozen=True)
class Direct:
    """h_pre(a, b) = a: the source value, as it arrives."""

    needs_target = False  # a class attribute, not a field: it is what Direct is

    def pre(self, src: Array, tgt: Array | None) -> Array:
        return src
