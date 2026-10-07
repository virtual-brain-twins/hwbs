"""Noise amplitudes and PRNG keys (design.md §4.5).

Sigma is diagonal in v1: one diffusion coefficient per state variable, in
[state] * ms^-1/2, possibly varying across nodes. It is consumed inside the stepper, which
owns the sqrt(dt) scaling. The input noise sigma_in of a discrete-time model is a per-step
amplitude in the units of its port, added after h_post.
"""

from collections.abc import Iterable

import jax
import jax.numpy as jnp
import numpy as np

from hwbs.errors import ConfigurationError, PortError
from hwbs.models.base import ContinuousModel, DiscreteModel
from hwbs.typing import ArrayLike, Key

# The root key when `simulate()` is given none: runs are reproducible unless asked otherwise.
DEFAULT_SEED = 0


def state_variable(model: ContinuousModel | DiscreteModel, name: str, where: str) -> str:
    """The state variable a `set_state_noise` handle names.

    A name is read as an input port where the model has one by that name -- a handle on the
    state variable the port feeds additively -- and as a state variable otherwise, which is
    what lets a model with a latent state address its noise at all.
    """
    if name in model.input_ports:
        if name not in model.additive_ports:
            raise ConfigurationError(
                f"{where}: input port '{name}' does not enter its state equation additively, so "
                "it is no handle on state noise; name a state variable instead"
            )
        return model.additive_ports[name]
    if name in model.state_vars:
        return name
    raise PortError(
        f"{where}: '{name}' is neither an input port {list(model.input_ports)} nor a state "
        f"variable {list(model.state_vars)}"
    )


def amplitude(sigma: ArrayLike, size: int, where: str) -> np.ndarray:
    """A diffusion coefficient per node, `(size,)`: a scalar broadcasts."""
    value = np.array(sigma, dtype=np.float64)
    if value.ndim == 0:
        value = np.full(size, value)
    elif value.shape != (size,):
        raise ConfigurationError(
            f"{where}: sigma has shape {value.shape}; expected a scalar or ({size},)"
        )
    if not np.all(np.isfinite(value)):
        raise ConfigurationError(f"{where}: sigma must be finite")
    if np.any(value < 0):
        raise ConfigurationError(f"{where}: sigma must be non-negative")
    value.flags.writeable = False
    return value


def root_key(key: Key | int | None) -> Key:
    """The key a run's noise derives from: a JAX key, or an integer seed."""
    if key is None:
        return jax.random.key(DEFAULT_SEED)
    if isinstance(key, int | np.integer) and not isinstance(key, bool):
        return jax.random.key(int(key))
    if isinstance(key, jax.Array):
        if jnp.issubdtype(key.dtype, jax.dtypes.prng_key) and key.shape == ():
            return key
        # A legacy raw key, as `jax.random.PRNGKey` makes.
        if key.dtype == jnp.uint32 and key.shape == (2,):
            return jax.random.wrap_key_data(key)
    raise TypeError(
        "key= must be a single JAX PRNG key (jax.random.key) or an integer seed, "
        f"got {type(key).__name__} {getattr(key, 'shape', '')}".rstrip()
    )


def initial_keys(root: Key, names: Iterable[str]) -> dict[str, Key]:
    """One key per subnetwork, split from `root` in name-sorted order.

    Sorted, so that permuting the subnetwork list changes nothing; sorted rather than hashed
    because `hash()` of a string is salted per process. Every subnetwork is given its place
    whether or not it draws, so adding noise to one leaves every other stream as it was.
    """
    ordered = sorted(names)
    keys = jax.random.split(root, len(ordered))
    return {name: keys[k] for k, name in enumerate(ordered)}


def is_key(value: object) -> bool:
    return (
        isinstance(value, jax.Array)
        and jnp.issubdtype(value.dtype, jax.dtypes.prng_key)
        and value.shape == ()
    )
