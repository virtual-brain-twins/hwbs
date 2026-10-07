"""The pass-through stepper of a discrete-time model.

There is nothing to integrate: the step is F itself, x_{k+1} = F(x_k, theta, I_k), plus the
state noise sqrt(dt) Sigma eta of modeling.md. The noise is drawn here, as for the continuous
schemes, so that its sqrt(dt) scaling sits in one place for both formalisms.
"""

from hwbs.integrate.stochastic import wiener_increment
from hwbs.typing import Array, DFun, InputOf, Key, Theta


def discrete(
    dfun: DFun,
    x: Array,
    theta: Theta,
    u_of: InputOf,
    dt: float,
    sigma: Array | None,
    key: Key | None,
) -> Array:
    """`F(x, theta, u) + sqrt(dt) sigma eta`. `dfun` is F, in the slot the Stepper protocol
    gives a derivative, holding its own key if it draws."""
    x_next = dfun(x, theta, u_of(0.0))
    if sigma is None:
        return x_next
    assert key is not None
    return x_next + wiener_increment(sigma, key, dt, x)
