"""Linear model: the analytic reference against which steppers and coupling are tested."""

from collections.abc import Sequence

import jax.numpy as jnp
import numpy as np
from jax import lax

from hwbs.errors import ConfigurationError
from hwbs.models.base import ContinuousModel, ParamSpec
from hwbs.typing import Array, ArrayLike, Theta


class Linear(ContinuousModel):
    """dx/dt = (A + gamma I) x + u,  y = x.

    `A` is `(d_x, d_x)` in 1/ms and shared by every node, like trained weights. `gamma` is a
    per-node shift of its spectrum, so nodes can relax at different rates while each stays
    solvable by one matrix exponential, `x(t) = expm((A + gamma I) t) x(0)` for `u = 0`.

    Every state variable is also an input port, entering its own equation additively, and an
    output port.

    Args:
        A: The `(d_x, d_x)` matrix, 1/ms.
        state_vars: The `d_x` names of the state variables, which also name the ports. Defaults
            to `x` for a 1x1 `A`, else `x0`, `x1`, ...
    """

    def __init__(
        self,
        A: ArrayLike = ((-1.0,),),
        state_vars: Sequence[str] | None = None,
    ) -> None:
        matrix = np.array(A, dtype=np.float64)
        if matrix.ndim != 2 or matrix.shape[0] != matrix.shape[1]:
            raise ConfigurationError(f"Linear: A must be a square matrix, got {matrix.shape}")
        d = matrix.shape[0]
        if state_vars is None:
            state_vars = ("x",) if d == 1 else tuple(f"x{k}" for k in range(d))
        if len(state_vars) != d:
            raise ConfigurationError(
                f"Linear: {len(state_vars)} state variable names for a {d}x{d} A"
            )
        matrix.flags.writeable = False
        self.A = matrix
        self.state_vars = tuple(state_vars)
        self.input_ports = self.state_vars
        self.output_ports = self.state_vars
        self.param_spec = {"gamma": ParamSpec(default=0.0, units="1/ms")}

    def dfun(self, x: Array, theta: Theta, u: Array) -> Array:
        # HIGHEST keeps a float32 matvec out of TF32 on GPUs that would otherwise use it; this
        # model is a reference, and reference arithmetic should not quietly lose ten bits.
        Ax = jnp.matmul(jnp.asarray(self.A), x, precision=lax.Precision.HIGHEST)
        return Ax + theta["gamma"] * x + u

    def observe(self, x: Array, theta: Theta) -> Array:
        return x
