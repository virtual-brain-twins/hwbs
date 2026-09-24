"""Wilson-Cowan excitatory-inhibitory population model."""

import math

import jax
import jax.numpy as jnp

from hwbs.models.base import ContinuousModel, ParamSpec
from hwbs.typing import Array, Theta

_POSITIVE = (0.0, math.inf)


def _sigmoid(v: Array, a: Array, thr: Array) -> Array:
    # Shifted so that S(0) = 0, as in Wilson & Cowan (1972).
    return jax.nn.sigmoid(a * (v - thr)) - jax.nn.sigmoid(-a * thr)


class WilsonCowan(ContinuousModel):
    """Wilson & Cowan (1972), with the input entering each rate equation additively:

        tau_e de/dt = -e + (k_e - r_e e) S_e(c_ee e - c_ei i + P) + tau_e u_e
        tau_i di/dt = -i + (k_i - r_i i) S_i(c_ie e - c_ii i + Q) + tau_i u_i

    with S(v) = 1 / (1 + exp(-a (v - thr))) - 1 / (1 + exp(a thr)).

    The input is additive, rather than inside the sigmoid as in the original, so that the ports
    `e` and `i` are handles on the diagonal of Sigma (modeling.md, §Summary of the noise
    handling), which the usage sketch relies on. `u` is in units of rate per ms.

    The defaults are the limit-cycle regime of the original paper, with tau in ms.
    """

    state_vars = ("e", "i")
    input_ports = ("e", "i")
    output_ports = ("e", "i")
    additive_ports = {"e": "e", "i": "i"}  # noqa: RUF012 -- read-only by convention
    param_spec = {  # noqa: RUF012
        "tau_e": ParamSpec(10.0, "ms", _POSITIVE),
        "tau_i": ParamSpec(10.0, "ms", _POSITIVE),
        "c_ee": ParamSpec(16.0),
        "c_ei": ParamSpec(12.0),
        "c_ie": ParamSpec(15.0),
        "c_ii": ParamSpec(3.0),
        "a_e": ParamSpec(1.3, "", _POSITIVE),
        "a_i": ParamSpec(2.0, "", _POSITIVE),
        "thr_e": ParamSpec(4.0),
        "thr_i": ParamSpec(3.7),
        "k_e": ParamSpec(1.0, "", _POSITIVE),
        "k_i": ParamSpec(1.0, "", _POSITIVE),
        "r_e": ParamSpec(1.0, "", _POSITIVE),
        "r_i": ParamSpec(1.0, "", _POSITIVE),
        "P": ParamSpec(1.25),
        "Q": ParamSpec(0.0),
    }

    def dfun(self, x: Array, theta: Theta, u: Array) -> Array:
        p = theta
        e, i = x[0], x[1]
        s_e = _sigmoid(p["c_ee"] * e - p["c_ei"] * i + p["P"], p["a_e"], p["thr_e"])
        s_i = _sigmoid(p["c_ie"] * e - p["c_ii"] * i + p["Q"], p["a_i"], p["thr_i"])
        de = (-e + (p["k_e"] - p["r_e"] * e) * s_e) / p["tau_e"] + u[0]
        di = (-i + (p["k_i"] - p["r_i"] * i) * s_i) / p["tau_i"] + u[1]
        return jnp.stack([de, di])

    def observe(self, x: Array, theta: Theta) -> Array:
        return x
