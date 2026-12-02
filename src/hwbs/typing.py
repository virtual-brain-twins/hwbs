"""Type aliases shared across the package."""

from collections.abc import Callable, Mapping
from decimal import Decimal
from fractions import Fraction

import jax
import numpy as np
import numpy.typing as npt

type Array = jax.Array
# What a user may pass where an array is expected, on the host: lists and scalars included.
type ArrayLike = npt.ArrayLike
type Key = jax.Array
"""A JAX PRNG key, from `jax.random.key` or `jax.random.PRNGKey`."""

type PortName = str
"""The name of an input or output port, as the model declares it."""

# Internally every time is an exact `Fraction` (see `timegrid.as_time`).
type Time = float | int | Fraction | Decimal | np.integer | np.floating
"""A time in ms: an `int`, a `float`, a `Fraction`, a `Decimal` or a NumPy scalar, not a string.

A float is read as the decimal it prints as, so `0.1` is exactly 1/10 and `dt=0.1` divides
`T=100.0` exactly. A `Fraction` gives times no decimal spells, such as `Fraction(1, 3)`.
"""

# One node's theta_i, as a model function sees it: parameter name -> scalar.
type Theta = Mapping[str, Array]

# f(x, theta, u), for one node or -- once vmapped -- for a whole subnetwork.
type DFun = Callable[[Array, Theta, Array], Array]

# The input as a function of stage time, measured in ms from the start of the step.
type InputOf = Callable[[float], Array]
