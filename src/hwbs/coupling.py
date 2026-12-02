"""Couplings: h^c_pre, the presynaptic transformation of one connection.

`h^m_post` is deliberately not here: it belongs to the input port, not to a connection.
"""

import math
from dataclasses import dataclass
from typing import Protocol, runtime_checkable

import jax
import jax.numpy as jnp

from hwbs.errors import ConfigurationError
from hwbs.typing import Array

__all__ = ["Coupling", "Difference", "Direct", "Kuramoto", "Sigmoidal"]


@runtime_checkable
class Coupling(Protocol):
    """h^c_pre(src, tgt), applied elementwise.

    To write one, implement `needs_target` and `pre`. A coupling ends up in the static plan of
    the jitted simulation, so it must be hashable; a frozen dataclass is the natural spelling.
    """

    @property
    def needs_target(self) -> bool:
        """Whether `pre` reads the target's own value, named by the connection's `ref_port`."""
        ...

    def pre(self, src: Array, tgt: Array | None) -> Array:
        """The transformed value of every (target, source) pair, before the weights multiply
        it and the sum over sources follows. JAX-traceable.

        Args:
            src: The delayed, pi_src-reduced source values, `(n_tgt, K)`: every source for a
                dense connection; for a sparse one, its widest fan-in, the shorter rows padded
                with edges of weight zero.
            tgt: For a coupling that `needs_target`, pi_tgt of the target's own current
                observables, `(n_tgt, 1)`; otherwise `None`.

        Returns:
            An array of the shape of `src`.
        """
        ...


@dataclass(frozen=True)
class Direct:
    """h_pre(a, b) = a: the source value, as it arrives."""

    needs_target = False  # a class attribute, not a field: it is what Direct is

    def pre(self, src: Array, tgt: Array | None) -> Array:
        return src


@dataclass(frozen=True)
class Difference:
    """h_pre(a, b) = a - b: diffusive coupling, the delayed source less the target's own current
    value. Needs `ref_port=`."""

    needs_target = True

    def pre(self, src: Array, tgt: Array | None) -> Array:
        assert tgt is not None
        return src - tgt


@dataclass(frozen=True)
class Kuramoto:
    """h_pre(a, b) = sin(a - b): phase coupling, the observables read as phases in radians.
    Needs `ref_port=`."""

    needs_target = True

    def pre(self, src: Array, tgt: Array | None) -> Array:
        assert tgt is not None
        return jnp.sin(src - tgt)


@dataclass(frozen=True)
class Sigmoidal:
    """h_pre(a, b) = 1 / (1 + exp(-gain (a - midpoint))): the source value through a logistic
    function, rising from 0 to 1 about `midpoint`; the weights scale it."""

    gain: float = 1.0
    midpoint: float = 0.0
    needs_target = False

    def __post_init__(self) -> None:
        for name in ("gain", "midpoint"):
            value = getattr(self, name)
            if not (isinstance(value, int | float) and math.isfinite(value)):
                raise ConfigurationError(
                    f"Sigmoidal: {name} must be a finite number, got {value!r}"
                )

    def pre(self, src: Array, tgt: Array | None) -> Array:
        return jax.nn.sigmoid(self.gain * (src - self.midpoint))
