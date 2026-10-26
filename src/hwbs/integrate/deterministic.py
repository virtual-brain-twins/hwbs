"""Deterministic fixed-step integrators."""

from hwbs.typing import Array, DFun, InputOf, Theta


def euler(
    dfun: DFun,
    x: Array,
    theta: Theta,
    u_of: InputOf,
    dt: float,
    sigma: Array | None,
    eta: Array | None,
) -> Array:
    """Forward Euler, order 1."""
    return x + dt * dfun(x, theta, u_of(0.0))


def heun(
    dfun: DFun,
    x: Array,
    theta: Theta,
    u_of: InputOf,
    dt: float,
    sigma: Array | None,
    eta: Array | None,
) -> Array:
    """Heun's method (explicit trapezoidal), order 2."""
    k1 = dfun(x, theta, u_of(0.0))
    k2 = dfun(x + dt * k1, theta, u_of(dt))
    return x + (0.5 * dt) * (k1 + k2)


def rk4(
    dfun: DFun,
    x: Array,
    theta: Theta,
    u_of: InputOf,
    dt: float,
    sigma: Array | None,
    eta: Array | None,
) -> Array:
    """The classical Runge-Kutta method, order 4."""
    half = 0.5 * dt
    k1 = dfun(x, theta, u_of(0.0))
    k2 = dfun(x + half * k1, theta, u_of(half))
    k3 = dfun(x + half * k2, theta, u_of(half))
    k4 = dfun(x + dt * k3, theta, u_of(dt))
    return x + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
