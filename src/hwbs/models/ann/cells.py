"""The cells of trained models (docs/reference/trained-model-format.md §5.3).

A cell maps the cell input `v` and a recurrent state `x` to the next state, `x' = cell(v, x)`;
the LSTM also carries a cell state `c`. A cell knows its sizes, `d_x` and `d_v`, from its arrays,
and checks that they agree with each other; whether `d_v` fits the model is the model's check.
Arrays are named as in the format, without the `cell/` prefix, which `name` supplies.
"""

from dataclasses import dataclass, field

import jax
import jax.numpy as jnp
import numpy as np

from hwbs.errors import ConfigurationError
from hwbs.models.ann.layers import MLP, assign, check_shape, constant, dense, label
from hwbs.typing import Array, ArrayLike


@dataclass(frozen=True, eq=False, init=False)
class ResidualMLP:
    """`x' = x + alpha * mlp([x, v])`, then `tanh` if `with_tanh`. `mlp` takes `d_x + d_v`
    inputs and gives `d_x` outputs; `alpha` is `(d_x,)`."""

    mlp: MLP
    alpha: np.ndarray
    with_tanh: bool
    name: str = field(repr=False)

    def __init__(self, mlp: MLP, alpha: ArrayLike, with_tanh: bool, *, name: str = "") -> None:
        assign(self, mlp=mlp, alpha=alpha, with_tanh=with_tanh, name=name)
        alpha = constant(self.alpha, label(self, self.name, "alpha"), 1)
        object.__setattr__(self, "alpha", alpha)
        if not isinstance(self.with_tanh, bool):
            raise ConfigurationError(f"{_where(self)}with_tanh must be a boolean")
        if self.mlp.n_out != self.d_x or self.mlp.n_in < self.d_x:
            raise ConfigurationError(
                f"{_where(self)}the MLP takes {self.mlp.n_in} inputs and gives {self.mlp.n_out} "
                f"outputs; expected d_x + d_v and d_x, with d_x = {self.d_x} from alpha"
            )

    @property
    def d_x(self) -> int:
        return self.alpha.shape[0]

    @property
    def d_v(self) -> int:
        return self.mlp.n_in - self.d_x

    def __call__(self, v: Array, x: Array, c: Array | None = None) -> tuple[Array, None]:
        x_next = x + jnp.asarray(self.alpha, x.dtype) * self.mlp(jnp.concatenate([x, v]))
        return (jnp.tanh(x_next) if self.with_tanh else x_next), None


@dataclass(frozen=True, eq=False, init=False)
class LPV:
    """Linear parameter-varying: `x' = x + A(v) x + offset(v)`, where
    `A = diag(W_diag v + b_diag) + U V^T` and `U`, `V` are `W_u v + b_u`, `W_v v + b_v` reshaped
    row-major to `(d_x, R)`. `W_diag` is `(d_x, d_v)`, `W_u` and `W_v` are `(d_x R, d_v)`, and
    `offset` takes `d_v` inputs and gives `d_x` outputs."""

    W_diag: np.ndarray
    b_diag: np.ndarray
    W_u: np.ndarray
    b_u: np.ndarray
    W_v: np.ndarray
    b_v: np.ndarray
    offset: MLP
    name: str = field(repr=False)

    def __init__(
        self,
        W_diag: ArrayLike,
        b_diag: ArrayLike,
        W_u: ArrayLike,
        b_u: ArrayLike,
        W_v: ArrayLike,
        b_v: ArrayLike,
        offset: MLP,
        *,
        name: str = "",
    ) -> None:
        assign(
            self,
            W_diag=W_diag,
            b_diag=b_diag,
            W_u=W_u,
            b_u=b_u,
            W_v=W_v,
            b_v=b_v,
            offset=offset,
            name=name,
        )
        for key in ("W_diag", "W_u", "W_v", "b_diag", "b_u", "b_v"):
            ndim = 2 if key.startswith("W") else 1
            object.__setattr__(
                self, key, constant(getattr(self, key), label(self, self.name, key), ndim)
            )
        d_x, d_v = self.b_diag.shape[0], self.W_diag.shape[1]
        check_shape(label(self, self.name, "W_diag"), self.W_diag, (d_x, d_v), "(d_x, d_v)")
        if d_x == 0 or self.W_u.shape[0] % d_x:
            raise ConfigurationError(
                f"{label(self, self.name, 'W_u')} has {self.W_u.shape[0]} rows, which is no "
                f"multiple of d_x = {d_x}"
            )
        rows = self.W_u.shape[0]
        check_shape(label(self, self.name, "W_u"), self.W_u, (rows, d_v), "(d_x R, d_v)")
        check_shape(label(self, self.name, "W_v"), self.W_v, (rows, d_v), "(d_x R, d_v)")
        check_shape(label(self, self.name, "b_u"), self.b_u, (rows,), "(d_x R,)")
        check_shape(label(self, self.name, "b_v"), self.b_v, (rows,), "(d_x R,)")
        if (self.offset.n_in, self.offset.n_out) != (d_v, d_x):
            raise ConfigurationError(
                f"{_where(self)}the offset MLP takes {self.offset.n_in} inputs and gives "
                f"{self.offset.n_out} outputs; expected d_v = {d_v} and d_x = {d_x}"
            )

    @property
    def d_x(self) -> int:
        return self.b_diag.shape[0]

    @property
    def d_v(self) -> int:
        return self.W_diag.shape[1]

    @property
    def rank(self) -> int:
        return self.W_u.shape[0] // self.d_x

    def __call__(self, v: Array, x: Array, c: Array | None = None) -> tuple[Array, None]:
        U = dense(self.W_u, self.b_u, v).reshape(self.d_x, self.rank)
        V = dense(self.W_v, self.b_v, v).reshape(self.d_x, self.rank)
        Ax = dense(self.W_diag, self.b_diag, v) * x + U @ (V.T @ x)
        return x + Ax + self.offset(v), None


@dataclass(frozen=True, eq=False, init=False)
class _Gated:
    """PyTorch's layout: `W_ih` `(G d_x, d_v)`, `W_hh` `(G d_x, d_x)`, `b_ih` and `b_hh`
    `(G d_x,)`, the rows stacked in `G` gate blocks."""

    W_ih: np.ndarray
    W_hh: np.ndarray
    b_ih: np.ndarray
    b_hh: np.ndarray
    name: str = field(repr=False)

    GATES = 0

    def __init__(
        self, W_ih: ArrayLike, W_hh: ArrayLike, b_ih: ArrayLike, b_hh: ArrayLike, *, name: str = ""
    ) -> None:
        assign(self, W_ih=W_ih, W_hh=W_hh, b_ih=b_ih, b_hh=b_hh, name=name)
        for key in ("W_ih", "W_hh", "b_ih", "b_hh"):
            ndim = 2 if key.startswith("W") else 1
            object.__setattr__(
                self, key, constant(getattr(self, key), label(self, self.name, key), ndim)
            )
        G, d_x = self.GATES, self.W_hh.shape[1]
        rows = G * d_x
        check_shape(label(self, self.name, "W_hh"), self.W_hh, (rows, d_x), f"({G} d_x, d_x)")
        check_shape(
            label(self, self.name, "W_ih"), self.W_ih, (rows, self.W_ih.shape[1]), f"({G} d_x, d_v)"
        )
        check_shape(label(self, self.name, "b_ih"), self.b_ih, (rows,), f"({G} d_x,)")
        check_shape(label(self, self.name, "b_hh"), self.b_hh, (rows,), f"({G} d_x,)")

    @property
    def d_x(self) -> int:
        return self.W_hh.shape[1]

    @property
    def d_v(self) -> int:
        return self.W_ih.shape[1]


@dataclass(frozen=True, eq=False, init=False)
class GRU(_Gated):
    """PyTorch's GRU cell, gates stacked reset, update, candidate."""

    GATES = 3

    def __call__(self, v: Array, x: Array, c: Array | None = None) -> tuple[Array, None]:
        ir, iq, ia = jnp.split(dense(self.W_ih, self.b_ih, v), 3)
        hr, hq, ha = jnp.split(dense(self.W_hh, self.b_hh, x), 3)
        r = jax.nn.sigmoid(ir + hr)
        q = jax.nn.sigmoid(iq + hq)
        a = jnp.tanh(ia + r * ha)
        return (1 - q) * a + q * x, None


@dataclass(frozen=True, eq=False, init=False)
class LSTM(_Gated):
    """PyTorch's LSTM cell, gates stacked input, forget, cell candidate, output."""

    GATES = 4

    def __call__(self, v: Array, x: Array, c: Array | None = None) -> tuple[Array, Array]:
        assert c is not None
        gates = dense(self.W_ih, self.b_ih, v) + dense(self.W_hh, self.b_hh, x)
        i, f, a, o = jnp.split(gates, 4)
        c_next = jax.nn.sigmoid(f) * c + jax.nn.sigmoid(i) * jnp.tanh(a)
        return jax.nn.sigmoid(o) * jnp.tanh(c_next), c_next


type Cell = ResidualMLP | LPV | GRU | LSTM


def _where(part: object) -> str:
    name = getattr(part, "name", "")
    return f"{type(part).__name__} '{name}': " if name else f"{type(part).__name__}: "
