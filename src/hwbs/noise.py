"""Noise amplitudes and PRNG keys (design.md §4.5).

Sigma is diagonal in v1: one diffusion coefficient per state variable, in
[state] * ms^-1/2, possibly varying across nodes. It is consumed inside the stepper, which
owns the sqrt(dt) scaling. The input noise sigma_in of a discrete-time model is a per-step
amplitude in the units of its port, added after h_post.

The two are separate quantities with separate methods, each addressing one namespace: state
noise a state variable, input noise an input port. Input noise is for discrete-time models
only. A continuous-time model generally uses its input nonlinearly, and the SDE formalism gives
a nonlinear function of white noise no meaning. A trained model needs it because its latent
state means little, while its inputs are what it was trained on.

The noise of a subnetwork's step `j` is a function of its consumer's key and `j` alone
(`step_key`). It can therefore be drawn ahead, a block of steps at a time, and a run split
anywhere continues the same stream. One draw per step was a few small operations whose fixed
cost was about half of a step on CPU for 76 nodes. `j` counts the subnetwork's own steps since
the initial condition, warm-up included. Base ticks would not do, since a faster subnetwork
elsewhere renumbers them.
"""

from collections.abc import Iterable

import jax
import jax.numpy as jnp
import numpy as np
from jax import lax

from hwbs.errors import ConfigurationError, PortError
from hwbs.models.base import ContinuousModel, DiscreteModel
from hwbs.typing import Array, ArrayLike, Key

# The root key when `simulate()` is given none: runs are reproducible unless asked otherwise.
DEFAULT_SEED = 0

# Noise is drawn for a block of supersteps at once (design.md §4.5): one draw per step is a few
# small operations whose fixed cost dominates a small network's step. None of these constants
# changes a result, since the noise of a step is a function of its key and its index alone;
# they only set speed and memory. Measured on CPU and GPU, with 20 to 20000 normals per step:
# blocks of 8 or more pay off at every size on CPU, where 64 is never better than 8 by much
# and, around 1000 normals a block, can be worse; on GPU larger blocks only help, and little.
BLOCK_NORMALS = 1024  # the normals a block aims at
MIN_BLOCK = 8  # supersteps
MAX_BLOCK = 64  # supersteps
MAX_BLOCK_NORMALS = 1 << 22  # the most a block may hold: 32 MB at float64


def state_variable(model: ContinuousModel | DiscreteModel, name: str, where: str) -> str:
    """The state variable `name` names, for state noise: never an input port, even one of the
    same name, since input noise is another quantity (modeling.md)."""
    if name not in model.state_vars:
        raise PortError(
            f"{where}: '{name}' is not a state variable {list(model.state_vars)}; state noise "
            "is set per state variable"
        )
    return name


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


def consumer_keys(
    key: Key, state_noise: bool, input_noise: bool, stochastic: bool
) -> tuple[Key | None, Key | None, Key | None]:
    """The keys of a subnetwork's consumers -- state noise, input noise, a probabilistic F --
    split from its key in that order, a place for each consumer present and none otherwise."""
    present = (state_noise, input_noise, stochastic)
    split = list(jax.random.split(key, sum(present)))
    k_state, k_input, k_model = (split.pop(0) if p else None for p in present)
    return k_state, k_input, k_model


def step_key(key: Key, j: Array) -> Key:
    """The key of step `j` of a stream: `j` folded in 32 bits at a time, low word first, so
    that no step count wraps around into a repeat of the noise."""
    j = jnp.asarray(j)
    low = lax.convert_element_type(j, jnp.uint32)
    high = (
        lax.convert_element_type(j >> 32, jnp.uint32)
        if j.dtype.itemsize > 4
        else jnp.zeros((), jnp.uint32)
    )
    return jax.random.fold_in(jax.random.fold_in(key, low), high)


def normals(key: Key, j0: Array, count: int, shape: tuple[int, ...], dtype: np.dtype) -> Array:
    """Standard normals of shape `shape` for steps `j0, ..., j0 + count - 1`, stacked on a
    leading axis: one draw for the block, each step's values a function of `key` and its
    index alone."""
    steps = j0 + jnp.arange(count, dtype=jnp.asarray(j0).dtype)
    return jax.vmap(lambda j: jax.random.normal(step_key(key, j), shape, dtype))(steps)


def block_size(normals_per_superstep: int) -> int:
    """Supersteps per block of drawn noise; 1 when nothing is drawn ahead."""
    if normals_per_superstep == 0:
        return 1
    block = min(MAX_BLOCK, max(MIN_BLOCK, BLOCK_NORMALS // normals_per_superstep))
    return max(1, min(block, MAX_BLOCK_NORMALS // normals_per_superstep))
