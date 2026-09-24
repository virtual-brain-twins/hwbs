"""Deterministic fixed-step integrators."""

from hwbs.typing import Array, DFun, InputOf, Key, Theta


def euler(dfun: DFun, x: Array, theta: Theta, u_of: InputOf, dt: float, key: Key | None) -> Array:
    """Forward Euler, order 1."""
    return x + dt * dfun(x, theta, u_of(0.0))


def heun(dfun: DFun, x: Array, theta: Theta, u_of: InputOf, dt: float, key: Key | None) -> Array:
    """Heun's method (explicit trapezoidal), order 2."""
    k1 = dfun(x, theta, u_of(0.0))
    k2 = dfun(x + dt * k1, theta, u_of(dt))
    return x + (0.5 * dt) * (k1 + k2)
