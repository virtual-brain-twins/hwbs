"""Stochastic fixed-step integrators, for state noise that is additive and diagonal.

The noise term is `Sigma dB` with `Sigma` constant in the state (modeling.md), so the Ito and
Stratonovich readings coincide and a Heun-type corrector is consistent. Without noise
(`sigma is None`) each scheme is its deterministic counterpart, operation for operation.
"""

import math

from hwbs.typing import Array, DFun, InputOf, Theta


def wiener_increment(sigma: Array, eta: Array, dt: float) -> Array:
    """`Sigma dB` over one step: `sqrt(dt) * sigma * eta`, eta standard normal per entry."""
    return math.sqrt(dt) * sigma * eta


def euler_maruyama(
    dfun: DFun,
    x: Array,
    theta: Theta,
    u_of: InputOf,
    dt: float,
    sigma: Array | None,
    eta: Array | None,
) -> Array:
    """Euler-Maruyama: strong order 1 for additive noise."""
    drift = x + dt * dfun(x, theta, u_of(0.0))
    if sigma is None:
        return drift
    assert eta is not None
    return drift + wiener_increment(sigma, eta, dt)


def heun_stochastic(
    dfun: DFun,
    x: Array,
    theta: Theta,
    u_of: InputOf,
    dt: float,
    sigma: Array | None,
    eta: Array | None,
) -> Array:
    """Stochastic Heun: predictor and corrector share one increment, made once per step.

    A second increment for the corrector would make the two stages see different Brownian
    paths, and the scheme would lose its order silently (design.md §4.5).
    """
    k1 = dfun(x, theta, u_of(0.0))
    if sigma is None:
        k2 = dfun(x + dt * k1, theta, u_of(dt))
        return x + (0.5 * dt) * (k1 + k2)
    assert eta is not None
    dw = wiener_increment(sigma, eta, dt)
    k2 = dfun(x + dt * k1 + dw, theta, u_of(dt))
    return x + (0.5 * dt) * (k1 + k2) + dw
