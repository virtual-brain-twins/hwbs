"""Input-port configuration: what a port does with what arrives.

Contributions from every coupling targeting a port are summed, then `h^m_post` is applied once.
It is configured per subnetwork, so two subnetworks sharing a model may differ.
"""

from collections.abc import Callable, Sequence
from types import MappingProxyType

import jax
import jax.numpy as jnp

from hwbs.errors import ConfigurationError
from hwbs.typing import Array

# h^m_post: R -> R, applied elementwise to a port's summed input over the nodes, `(n_nodes,)`.
type PostFn = Callable[[Array], Array]
type Post = str | PostFn
"""A port's post-synaptic transformation: `'identity'`, `'tanh'`, `'sigmoid'`, `'relu'`, or a
JAX-traceable function applied elementwise to the port's summed input, `(n_nodes,)`."""

# The standard ones, by the names set_post() accepts. None is the identity, which the runtime
# skips rather than calls.
POSTS: MappingProxyType[str, PostFn | None] = MappingProxyType(
    {
        "identity": None,
        "tanh": jnp.tanh,
        "sigmoid": jax.nn.sigmoid,
        "relu": jax.nn.relu,
    }
)


def resolve_post(post: Post, where: str) -> PostFn | None:
    """A name from `POSTS` or a function -> the function, or None for the identity."""
    if isinstance(post, str):
        if post not in POSTS:
            raise ConfigurationError(
                f"{where}: unknown post-synaptic transformation '{post}'; "
                f"available are {sorted(POSTS)}, or a function"
            )
        return POSTS[post]
    if not callable(post):
        raise TypeError(f"{where}: post must be a name or a function, got {type(post).__name__}")
    return post


def inputs(columns: Sequence[Array | None], posts: Sequence[PostFn | None], like: Array) -> Array:
    """Summed coupling per port -> the input `u`, `(n_nodes, d_I)`.

    A port nothing targets is `None` and contributes zero. It keeps the identity post, which
    `configure()` enforces, so that zero is exact rather than `h_post(0)`.
    """
    zeros = jnp.zeros(like.shape[:1], dtype=like.dtype)
    ported = []
    for column, post in zip(columns, posts, strict=True):
        if column is None:
            ported.append(zeros)
        else:
            ported.append(column if post is None else post(column))
    if not ported:  # a model without input ports
        return jnp.zeros((*like.shape[:1], 0), dtype=like.dtype)
    return jnp.stack(ported, axis=-1)
