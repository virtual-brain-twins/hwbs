"""Analytic references. Infrastructure for the tests, not tests themselves."""

import numpy as np
import scipy.integrate
import scipy.linalg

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
