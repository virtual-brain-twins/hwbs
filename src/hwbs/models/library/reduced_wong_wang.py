"""Reduced Wong-Wang model, one excitatory pool per node."""

import math

import jax.numpy as jnp

from hwbs.models.base import ContinuousModel, ParamSpec
from hwbs.typing import Array, Theta

_POSITIVE = (0.0, math.inf)


class ReducedWongWang(ContinuousModel):
    """Wong & Wang (2006), reduced as in Deco et al. (2013), in the form of TVB's
    `ReducedWongWang`:

        x     = w J_N S + I_o + J_N u
        H(x)  = (a x - b) / (1 - exp(-d (a x - b)))
        dS/dt = -S / tau_s + (1 - S) gamma H(x)

    `S` is the synaptic gating variable, in [0, 1]. The one input port, `S`, enters the
    synaptic current `x` scaled by `J_N`, as TVB adds its coupling term.

    The defaults are TVB's, with time in ms and `H` in kHz.
    """

    state_vars = ("S",)
    input_ports = ("S",)
    output_ports = ("S",)
    param_spec = {  # noqa: RUF012
        "a": ParamSpec(0.270, "1/nC", _POSITIVE),
        "b": ParamSpec(0.108, "kHz"),
        "d": ParamSpec(154.0, "ms", _POSITIVE),
        "gamma": ParamSpec(0.641, "", _POSITIVE),
        "tau_s": ParamSpec(100.0, "ms", _POSITIVE),
        "w": ParamSpec(0.6, "", (0.0, math.inf)),
        "J_N": ParamSpec(0.2609, "nA", _POSITIVE),
        "I_o": ParamSpec(0.33, "nA"),
    }

    def dfun(self, x: Array, theta: Theta, u: Array) -> Array:
        p = theta
        S = x[0]
        z = p["a"] * (p["w"] * p["J_N"] * S + p["I_o"] + p["J_N"] * u[0]) - p["b"]
        H = z / (1.0 - jnp.exp(-p["d"] * z))
        return jnp.stack([-S / p["tau_s"] + (1.0 - S) * p["gamma"] * H])

    def observe(self, x: Array, theta: Theta) -> Array:
        return x
