"""Jansen-Rit cortical column model."""

import math

import jax.numpy as jnp

from hwbs.models.base import ContinuousModel, ParamSpec
from hwbs.typing import Array, Theta

_POSITIVE = (0.0, math.inf)


class JansenRit(ContinuousModel):
    """Jansen & Rit (1995), in the form of TVB's `JansenRit`:

        dy0/dt = y3
        dy1/dt = y4
        dy2/dt = y5
        dy3/dt = A a S(y1 - y2) - 2 a y3 - a^2 y0
        dy4/dt = A a (mu + a_2 J S(a_1 J y0) + u) - 2 a y4 - a^2 y1
        dy5/dt = B b a_4 J S(a_3 J y0) - 2 b y5 - b^2 y2

    with S(v) = 2 nu_max / (1 + exp(r (v0 - v))).

    The one input port, `y1`, is a firing rate in 1/ms added to the mean drive `mu` of the
    excitatory interneurons, as TVB adds its coupling term. Every state variable is an output
    port; the usual coupling signal and EEG proxy is `y1 - y2`, selected with
    `reduce_ports=[1.0, -1.0]` over `["y1", "y2"]`.

    The defaults are TVB's, with time in ms and potentials in mV.
    """

    state_vars = ("y0", "y1", "y2", "y3", "y4", "y5")
    input_ports = ("y1",)
    output_ports = ("y0", "y1", "y2", "y3", "y4", "y5")
    param_spec = {  # noqa: RUF012
        "A": ParamSpec(3.25, "mV", _POSITIVE),
        "B": ParamSpec(22.0, "mV", _POSITIVE),
        "a": ParamSpec(0.1, "1/ms", _POSITIVE),
        "b": ParamSpec(0.05, "1/ms", _POSITIVE),
        "v0": ParamSpec(5.52, "mV"),
        "nu_max": ParamSpec(0.0025, "1/ms", _POSITIVE),
        "r": ParamSpec(0.56, "1/mV", _POSITIVE),
        "J": ParamSpec(135.0, "", _POSITIVE),
        "a_1": ParamSpec(1.0, "", _POSITIVE),
        "a_2": ParamSpec(0.8, "", _POSITIVE),
        "a_3": ParamSpec(0.25, "", _POSITIVE),
        "a_4": ParamSpec(0.25, "", _POSITIVE),
        "mu": ParamSpec(0.22, "1/ms"),
    }

    def dfun(self, x: Array, theta: Theta, u: Array) -> Array:
        p = theta
        y0, y1, y2, y3, y4, y5 = x[0], x[1], x[2], x[3], x[4], x[5]

        def S(v: Array) -> Array:
            return 2.0 * p["nu_max"] / (1.0 + jnp.exp(p["r"] * (p["v0"] - v)))

        a, b = p["a"], p["b"]
        drive_e = p["mu"] + p["a_2"] * p["J"] * S(p["a_1"] * p["J"] * y0) + u[0]
        drive_i = p["a_4"] * p["J"] * S(p["a_3"] * p["J"] * y0)
        return jnp.stack(
            [
                y3,
                y4,
                y5,
                p["A"] * a * S(y1 - y2) - 2.0 * a * y3 - a**2 * y0,
                p["A"] * a * drive_e - 2.0 * a * y4 - a**2 * y1,
                p["B"] * b * drive_i - 2.0 * b * y5 - b**2 * y2,
            ]
        )

    def observe(self, x: Array, theta: Theta) -> Array:
        return x
