"""Montbrio-Pazo-Roxin mean field of quadratic integrate-and-fire neurons."""

import math

import jax.numpy as jnp

from hwbs.models.base import ContinuousModel, ParamSpec
from hwbs.typing import Array, Theta

_POSITIVE = (0.0, math.inf)


class MontbrioPazoRoxin(ContinuousModel):
    """Montbrio, Pazo & Roxin (2015), in the form of TVB's `MontbrioPazoRoxin`:

        tau dr/dt = Delta / (pi tau) + 2 V r
        tau dV/dt = V^2 - (pi tau r)^2 + eta + J tau r + I + cr u_r + cv u_V

    `r` is the population firing rate and `V` the mean membrane potential. The two input ports,
    `Cr` and `Cv`, are coupling through the rate and through the potential, weighted by `cr` and
    `cv` as in TVB.

    The defaults are TVB's, with time in ms.
    """

    state_vars = ("r", "V")
    input_ports = ("Cr", "Cv")
    output_ports = ("r", "V")
    param_spec = {  # noqa: RUF012
        "tau": ParamSpec(1.0, "ms", _POSITIVE),
        "Delta": ParamSpec(1.0, "", (0.0, math.inf)),
        "eta": ParamSpec(-5.0),
        "J": ParamSpec(15.0),
        "I": ParamSpec(0.0),
        "cr": ParamSpec(1.0),
        "cv": ParamSpec(0.0),
    }

    def dfun(self, x: Array, theta: Theta, u: Array) -> Array:
        p = theta
        r, V, tau = x[0], x[1], p["tau"]
        dr = (p["Delta"] / (jnp.pi * tau) + 2.0 * V * r) / tau
        dV = (
            V**2
            - (jnp.pi * tau * r) ** 2
            + p["eta"]
            + p["J"] * tau * r
            + p["I"]
            + p["cr"] * u[0]
            + p["cv"] * u[1]
        ) / tau
        return jnp.stack([dr, dV])

    def observe(self, x: Array, theta: Theta) -> Array:
        return x
