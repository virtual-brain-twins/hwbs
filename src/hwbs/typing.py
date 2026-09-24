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
type PortName = str

# A time as the user writes it, in ms. Internally every time is an exact `Fraction` (see
# `timegrid.as_time`), so a float is only ever the spelling of a decimal.
type Time = float | int | Fraction | Decimal | np.integer | np.floating

# One node's theta_i, as a model function sees it: parameter name -> scalar.
type Theta = Mapping[str, Array]

# f(x, theta, u), for one node or -- once vmapped -- for a whole subnetwork.
type DFun = Callable[[Array, Theta, Array], Array]

# The input as a function of stage time, measured in ms from the start of the step.
type InputOf = Callable[[float], Array]
