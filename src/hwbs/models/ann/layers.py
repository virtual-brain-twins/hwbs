"""Dense layers and MLPs (docs/trained_model_format.md §5.1), and the conventions every part of a
trained model shares: its arrays are float64 NumPy constants, read-only, cast to the precision of
the state where they are used; and it checks its own arrays when it is built.

A part names its arrays in errors by the keys a file gives them. The reader sets each part's
`name` to its prefix in the file (`cell`, `observation`, ...), so an error names the entry at
fault; a part built by hand has no name, and its arrays are named within it.
"""

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from types import MappingProxyType

import jax
import jax.numpy as jnp
import numpy as np
from jax import lax

from hwbs.errors import ConfigurationError
from hwbs.typing import Array, ArrayLike

ACTIVATIONS: Mapping[str, Callable[[Array], Array]] = MappingProxyType(
    {"relu": jax.nn.relu, "tanh": jnp.tanh, "elu": jax.nn.elu, "silu": jax.nn.silu}
)


def dense(W: np.ndarray, b: np.ndarray, v: Array) -> Array:
    """`W v + b`, the weights cast to the precision of `v`."""
    # HIGHEST keeps a float32 matvec out of TF32 on GPUs that would otherwise use it.
    return jnp.matmul(jnp.asarray(W, v.dtype), v, precision=lax.Precision.HIGHEST) + jnp.asarray(
        b, v.dtype
    )


def label(part: object, name: str, key: str) -> str:
    """How the array `key` of a part is named in errors: by its file key when the part has a
    name, within the part otherwise."""
    return f"array '{name}/{key}'" if name else f"{type(part).__name__} array '{key}'"


def constant(value: ArrayLike, what: str, ndim: int) -> np.ndarray:
    """`value` as a read-only float64 array of `ndim` dimensions, finite."""
    try:
        array = np.array(value, dtype=np.float64)
    except (TypeError, ValueError) as e:
        raise ConfigurationError(f"{what} is not an array of numbers") from e
    if array.ndim != ndim:
        raise ConfigurationError(f"{what} has shape {array.shape}; expected {ndim}-D")
    if not np.all(np.isfinite(array)):
        raise ConfigurationError(f"{what} has non-finite values")
    array.flags.writeable = False
    return array


def assign(part: object, **values: object) -> None:
    """Set the fields of a frozen part, in its `__init__`."""
    for key, value in values.items():
        object.__setattr__(part, key, value)


def check_shape(what: str, array: np.ndarray, shape: tuple[int, ...], meaning: str) -> None:
    if array.shape != shape:
        spelt = f"({shape[0]},)" if len(shape) == 1 else str(shape)
        raise ConfigurationError(
            f"{what} has shape {array.shape}; expected {spelt}"
            + (f" = {meaning}" if meaning else "")
        )


@dataclass(frozen=True, eq=False, init=False)
class MLP:
    """Dense layers `W v + b`, each followed by `activation` except the last (§5.1).

    `layers` is a sequence of `(W, b)` pairs, `W` of shape `(out, in)` and `b` of shape `(out,)`,
    each layer taking as many inputs as the one before gives. With one layer, the MLP is affine.
    """

    layers: tuple[tuple[np.ndarray, np.ndarray], ...]
    activation: str
    name: str = field(repr=False)

    def __init__(
        self,
        layers: Sequence[tuple[ArrayLike, ArrayLike]],
        activation: str = "relu",
        *,
        name: str = "",
    ) -> None:
        assign(self, activation=activation, name=name)
        if self.activation not in ACTIVATIONS:
            raise ConfigurationError(
                f"{self._where()}unknown activation {self.activation!r}; known are "
                f"{list(ACTIVATIONS)}"
            )
        if not layers:
            raise ConfigurationError(f"{self._where()}no layers; an MLP has one at least")
        checked: list[tuple[np.ndarray, np.ndarray]] = []
        for k, (W_, b_) in enumerate(layers):
            W = constant(W_, label(self, self.name, f"W{k}"), 2)
            if checked and W.shape[1] != checked[-1][0].shape[0]:
                raise ConfigurationError(
                    f"{label(self, self.name, f'W{k}')} has shape {W.shape}; expected "
                    f"(*, {checked[-1][0].shape[0]}) = (*, rows of {self._key(f'W{k - 1}')})"
                )
            b = constant(b_, label(self, self.name, f"b{k}"), 1)
            check_shape(
                label(self, self.name, f"b{k}"),
                b,
                (W.shape[0],),
                f"(rows of {self._key(f'W{k}')},)",
            )
            checked.append((W, b))
        object.__setattr__(self, "layers", tuple(checked))

    @property
    def n_in(self) -> int:
        return self.layers[0][0].shape[1]

    @property
    def n_out(self) -> int:
        return self.layers[-1][0].shape[0]

    def __call__(self, v: Array) -> Array:
        act = ACTIVATIONS[self.activation]
        for k, (W, b) in enumerate(self.layers):
            v = dense(W, b, v)
            if k < len(self.layers) - 1:
                v = act(v)
        return v

    def _key(self, key: str) -> str:
        return f"{self.name}/{key}" if self.name else key

    def _where(self) -> str:
        return f"MLP '{self.name}': " if self.name else "MLP: "
