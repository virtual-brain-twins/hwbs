"""Analytic references. Infrastructure for the tests, not tests themselves."""

import jax
import jax.numpy as jnp
import numpy as np
import scipy.integrate
import scipy.linalg

import hwbs
from hwbs.models import ParamSpec

# A damped rotation, 1/ms: oscillatory enough that a stepper's phase error shows, damped
# enough that nothing grows. Period ~6.3 ms.
DAMPED_ROTATION = np.array([[-0.1, 1.0], [-1.0, -0.1]])


def linear_solution(A: np.ndarray, gamma: float, x0: np.ndarray, t: np.ndarray) -> np.ndarray:
    """x(t) of dx/dt = (A + gamma I) x, x(0) = x0, at each time in `t`: `(len(t), d)`."""
    M = A + gamma * np.eye(len(A))
    return np.stack([scipy.linalg.expm(M * tk) @ x0 for tk in t])


def convergence_order(dts: np.ndarray, errors: np.ndarray) -> float:
    """Least-squares slope of log(error) against log(dt)."""
    return float(np.polyfit(np.log(dts), np.log(errors), 1)[0])


def linear_dde_solution(
    a: float, b: float, tau: float, x0: float, t: np.ndarray, rtol: float = 1e-12
) -> np.ndarray:
    """x(t) of dx/dt = a x(t) + b x(t - tau), resting at x0 for t <= 0, at each time in `t`.

    Method of steps: on each interval of length tau the delayed term is the previous
    interval's dense output, so every piece is an ODE solved to `rtol`.
    """
    pieces: list = []

    def past(s: float) -> float:
        if s <= 0:
            return x0
        k = min(int(np.ceil(s / tau)) - 1, len(pieces) - 1)
        return float(pieces[k](s)[0])

    start = x0
    for k in range(int(np.ceil(t.max() / tau))):
        sol = scipy.integrate.solve_ivp(
            lambda s, x: a * x + b * past(s - tau),
            (k * tau, (k + 1) * tau),
            [start],
            method="DOP853",
            rtol=rtol,
            atol=rtol * 1e-2,
            dense_output=True,
        )
        pieces.append(sol.sol)
        start = float(sol.y[0, -1])
    return np.array([past(tk) for tk in t])


class LinearMap(hwbs.DiscreteModel):
    """x_{k+1} = a x_k + u_k + c eta_k, y = x: the discrete-time analytic reference.

    `a` and `c` are per-node parameters; `c eta` is the model's own draw, made only when it is
    built `stochastic`, and is how a probabilistic F is tested. Its stationary variance is
    `c^2 / (1 - a^2)`, and each noise source adds its own per-step variance to the numerator.
    The input enters through a non-additive port, so the state variable is named directly.
    """

    state_vars = ("x",)
    input_ports = ("u",)
    output_ports = ("x",)
    additive_ports = {}  # noqa: RUF012

    def __init__(self, dt=1.0, stochastic=False):
        self.dt = dt
        self.stochastic = stochastic
        self.param_spec = {"a": ParamSpec(default=0.5), "c": ParamSpec(default=0.0)}

    def step(self, x, theta, u, key):
        x_next = theta["a"] * x + u
        if key is None:
            return x_next
        return x_next + theta["c"] * jax.random.normal(key, x.shape, x.dtype)

    def observe(self, x, theta):
        return jnp.asarray(x)
