"""The BOLD monitor: Balloon-Windkessel haemodynamics driven by the reduced observables
(design.md §4.6).

Per node and channel, the reduced observable `u` drives a vasodilatory signal `s`, blood inflow
`f`, venous volume `v` and deoxyhaemoglobin content `q` (Friston et al. 2000, with the log-space
states of Stephan et al. 2007, which keep `f`, `v` and `q` positive):

    ds/dt     = efficacy u - kappa s - gamma (f - 1)
    d ln f/dt = s / f
    d ln v/dt = (f - v^(1/alpha)) / (tau v)
    d ln q/dt = (f E(f) / rho - v^(1/alpha) q / v) / (tau q),   E(f) = 1 - (1 - rho)^(1/f)

    BOLD      = v0 (k1 (1 - q) + k2 (1 - q / v) + k3 (1 - v))

Time is in ms, so the rates carry ms: the literature's kappa = 0.65 s^-1 is 0.65e-3 ms^-1,
gamma = 0.41 s^-2 is 0.41e-6 ms^-2, and an efficacy of 1 s^-2 per unit of `u` is 1e-6 ms^-2.

The state starts at rest, s = 0 and f = v = q = 1 -- all zero in log space -- whatever the
network's initial state: the steady state for a constant input need not exist, the input being
whatever the observables are. Warm-up is what carries it past its own transient.

The sample produced by a step stands for the interval that step covered, as an averaged sample
stands for its half-open window: the haemodynamics integrate across `(t_k, t_{k+1}]` with
`u = y_{k+1}` held, and the BOLD signal at `t_{k+1}` is what enters the temporal average. They
integrate at the monitored subnetwork's own dt, in `n_substeps` RK4 steps of at most
`MAX_SUBSTEP` each.
"""

import math
from collections.abc import Sequence
from dataclasses import dataclass
from fractions import Fraction

import jax.numpy as jnp
import numpy as np
from jax import lax

from hwbs.errors import ConfigurationError
from hwbs.integrate.deterministic import rk4
from hwbs.monitors.select import ReducePorts
from hwbs.monitors.temporal import Align, TemporalAverage
from hwbs.typing import Array, PortName, Theta, Time

# The longest RK4 step the haemodynamics take, ms. Their fastest rate is about 3 s^-1, so this
# keeps h * lambda near 0.03, where the integration error is far below that of holding u.
MAX_SUBSTEP = Fraction(10)

N_HAEMODYNAMIC = 4  # s, ln f, ln v, ln q


@dataclass(frozen=True)
class BoldPlan:
    """The haemodynamic constants and the substepping of one Bold monitor; static."""

    efficacy: float
    kappa: float
    gamma: float
    tau: float
    alpha: float
    rho: float
    v0: float
    k1: float
    k2: float
    k3: float
    n_substeps: int
    substep: float  # ms

    def rest(self, shape: tuple[int, ...], dtype: np.dtype) -> Array:
        """At rest, s = 0 and f = v = q = 1: zero in log space."""
        return jnp.zeros((*shape, N_HAEMODYNAMIC), dtype=dtype)

    def advance(self, state: Array, u: Array) -> Array:
        """The haemodynamic state one subnetwork step on, driven by `u` held across it."""

        def dfun(x: Array, theta: Theta, u: Array) -> Array:
            return self._dfun(x, u)

        def substep(x: Array) -> Array:
            return rk4(dfun, x, {}, lambda _: u, self.substep, None, None)

        if self.n_substeps == 1:
            return substep(state)
        return lax.fori_loop(0, self.n_substeps, lambda _, x: substep(x), state)

    def signal(self, state: Array) -> Array:
        """The BOLD signal, one value per channel."""
        v, q = jnp.exp(state[..., 2]), jnp.exp(state[..., 3])
        return self.v0 * (self.k1 * (1.0 - q) + self.k2 * (1.0 - q / v) + self.k3 * (1.0 - v))

    def _dfun(self, x: Array, u: Array) -> Array:
        s, lf, lv, lq = (x[..., k] for k in range(N_HAEMODYNAMIC))
        f, v, q = jnp.exp(lf), jnp.exp(lv), jnp.exp(lq)
        v_out = jnp.exp(lv / self.alpha)  # outflow, v^(1/alpha)
        # E(f) / rho, written so that it is exactly one at f = 1, where the power is exact: rest
        # is then a fixed point to the last bit, and silence stays silent. Both sides of the
        # ratio round in the working dtype for that.
        retained = jnp.asarray(1.0 - self.rho, dtype=f.dtype)
        extraction = (1.0 - retained ** (1.0 / f)) / (1.0 - retained)
        ds = self.efficacy * u - self.kappa * s - self.gamma * (f - 1.0)
        dlf = s / f
        dlv = (f - v_out) / (self.tau * v)
        dlq = (f * extraction - v_out * q / v) / (self.tau * q)
        return jnp.stack([ds, dlf, dlv, dlq], axis=-1)


class Bold(TemporalAverage):
    """The BOLD signal of the reduced observables, averaged over `window` and emitted every
    `dt` ms -- a `TemporalAverage` with a Balloon-Windkessel stage ahead of the average.

    `ports`, `dt`, `window`, `align` and `reduce_ports` are those of `TemporalAverage`; `dt`
    is the repetition time. Each channel drives haemodynamics of its own, which start at rest:
    a `warmup` in `simulate` carries them past their initial transient. The keyword
    arguments are the haemodynamic constants of the module docstring, in ms units; `k1`, `k2`,
    `k3` default to `7 rho`, `2` and `2 rho - 0.2`.
    """

    def __init__(
        self,
        ports: PortName | Sequence[PortName],
        dt: Time | None,
        window: Time | None = None,
        align: Align = "causal",
        reduce_ports: ReducePorts = "none",
        *,
        efficacy: float = 1e-6,
        kappa: float = 0.65e-3,
        gamma: float = 0.41e-6,
        tau: float = 980.0,
        alpha: float = 0.32,
        rho: float = 0.34,
        v0: float = 0.02,
        k1: float | None = None,
        k2: float | None = None,
        k3: float | None = None,
    ) -> None:
        super().__init__(ports, dt, window, align, reduce_ports)
        for name, value in (
            ("efficacy", efficacy),
            ("kappa", kappa),
            ("gamma", gamma),
            ("tau", tau),
            ("alpha", alpha),
            ("v0", v0),
        ):
            _check(name, value, positive=True)
        _check("rho", rho, positive=True)
        if not rho < 1:
            raise ConfigurationError(f"Bold: rho is an extraction fraction below 1, got {rho!r}")
        self.efficacy = float(efficacy)
        self.kappa = float(kappa)
        self.gamma = float(gamma)
        self.tau = float(tau)
        self.alpha = float(alpha)
        self.rho = float(rho)
        self.v0 = float(v0)
        self.k1 = 7.0 * self.rho if k1 is None else _check("k1", k1)
        self.k2 = 2.0 if k2 is None else _check("k2", k2)
        self.k3 = 2.0 * self.rho - 0.2 if k3 is None else _check("k3", k3)

    def plan(self, step: Fraction) -> BoldPlan:
        """The static plan at the monitored subnetwork's `step`, ms."""
        n_substeps = math.ceil(step / MAX_SUBSTEP)
        return BoldPlan(
            efficacy=self.efficacy,
            kappa=self.kappa,
            gamma=self.gamma,
            tau=self.tau,
            alpha=self.alpha,
            rho=self.rho,
            v0=self.v0,
            k1=self.k1,
            k2=self.k2,
            k3=self.k3,
            n_substeps=n_substeps,
            substep=float(step / n_substeps),
        )

    def __repr__(self) -> str:
        return (
            f"Bold(ports={list(self.ports)}, dt={self.dt}, window={self.window}, "
            f"align={self.align!r}, reduce_ports={self.reduce_ports!r})"
        )


def _check(name: str, value: float, positive: bool = False) -> float:
    if not (isinstance(value, int | float) and math.isfinite(value)):
        raise ConfigurationError(f"Bold: {name} must be a finite number, got {value!r}")
    if positive and not value > 0:
        raise ConfigurationError(f"Bold: {name} must be positive, got {value!r}")
    return float(value)
