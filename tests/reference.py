"""Analytic references. Infrastructure for the tests, not tests themselves."""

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
    built `stochastic` -- `eta` is then the one normal `eps` the loop hands F per step -- and is
    how a probabilistic F is tested. Its stationary variance is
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
        self.n_eps = 1 if stochastic else 0
        self.param_spec = {"a": ParamSpec(default=0.5), "c": ParamSpec(default=0.0)}

    def step(self, x, theta, u, eps):
        x_next = theta["a"] * x + u
        if eps is None:
            return x_next
        return x_next + theta["c"] * eps

    def observe(self, x, theta):
        return jnp.asarray(x)


def balloon_windkessel(
    u: np.ndarray,
    dt: float,
    efficacy: float = 1e-6,
    kappa: float = 0.65e-3,
    gamma: float = 0.41e-6,
    tau: float = 980.0,
    alpha: float = 0.32,
    rho: float = 0.34,
    v0: float = 0.02,
) -> np.ndarray:
    """The BOLD signal of Friston et al. (2000) driven by `u`, `(n_steps, ...)`, from rest.

    Sample `k` holds across the step ending at `(k + 1) dt` and the result is the signal at
    that endpoint. Integrated in the original variables f, v, q -- not the log space of
    `hwbs.monitors.bold` -- to tight tolerance, interval by interval.
    """
    k1, k2, k3 = 7 * rho, 2.0, 2 * rho - 0.2

    def rhs(t, x, drive):
        s, f, v, q = x.reshape(4, -1)
        outflow = v ** (1 / alpha)
        extraction = 1 - (1 - rho) ** (1 / f)
        return np.concatenate(
            [
                efficacy * drive - kappa * s - gamma * (f - 1),
                s,
                (f - outflow) / tau,
                (f * extraction / rho - outflow * q / v) / tau,
            ]
        )

    u = np.asarray(u, dtype=np.float64)
    flat = u.reshape(len(u), -1)
    n = flat.shape[1]
    x = np.concatenate([np.zeros(n), np.ones(3 * n)])
    out = []
    for drive in flat:
        x = scipy.integrate.solve_ivp(
            rhs, (0.0, dt), x, args=(drive,), method="DOP853", rtol=1e-12, atol=1e-14
        ).y[:, -1]
        _, _, v, q = x.reshape(4, -1)
        out.append(v0 * (k1 * (1 - q) + k2 * (1 - q / v) + k3 * (1 - v)))
    return np.stack(out).reshape(u.shape)
