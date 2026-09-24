"""Analytic references. Infrastructure for the tests, not tests themselves."""

import numpy as np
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
