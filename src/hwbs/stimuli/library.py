"""The library stimuli with a closed-form time course: `Constant`, `Pulse`, `Sinusoid`.

Each is written for one node, its parameters per node and dynamic. Where a time course has edges,
they are decided with `edge_tolerance`, so that an edge meant to fall on a grid point does, even
though the time it is compared at went through float arithmetic (`onset + n * period`).
"""

import math
from types import MappingProxyType

import jax.numpy as jnp

from hwbs.errors import ConfigurationError
from hwbs.models.base import ParamSpec
from hwbs.stimuli.base import Stimulus, edge_tolerance
from hwbs.typing import Array, ArrayLike, PortName, Theta


class Constant(Stimulus):
    """A drive constant in time: `s_i(t) = weights_i * value_i`.

    Args:
        port: The input port driven.
        value: In the units of the port; a scalar, or `(size,)` for one value per node.
        weights: The weight of each node, a scalar or `(size,)`; zero leaves a node
            unstimulated.
        name: How `simulate(parameters=...)` refers to the stimulus, to override its values;
            without one, they keep the values given here. Unique in the network, among the
            names of its subnetworks and connections too.
    """

    param_spec = MappingProxyType({"value": ParamSpec()})

    def __init__(
        self,
        port: PortName,
        *,
        value: ArrayLike,
        weights: ArrayLike = 1.0,
        name: str | None = None,
    ) -> None:
        super().__init__(port, weights=weights, parameters={"value": value}, name=name)

    def value(self, t: Array, theta: Theta) -> Array:
        return jnp.asarray(theta["value"], dtype=jnp.result_type(t))


class Pulse(Stimulus):
    """A rectangular pulse, or a train of them: `amplitude` on `[onset, onset + duration)`, and
    with `period`, again from every `onset + n * period`, for `count` pulses.

    An edge that falls on a step's time, within the rounding of the times given, counts as on
    it: a pulse from 0.3 to 0.5 ms covers exactly the steps at 0.3 and 0.4 ms of a 0.1 ms
    subnetwork. The gradient with respect to the timing is zero, as for any step function.

    Args:
        port: The input port driven.
        amplitude: In the units of the port; a scalar or `(size,)`.
        onset: The start of the first pulse, ms on the simulation clock; a scalar or `(size,)`.
        duration: The length of each pulse, ms.
        period: The interval between the onsets of consecutive pulses, ms. None for a single
            pulse.
        count: The number of pulses in the train; None for no end. Only with `period`.
        weights: The weight of each node, a scalar or `(size,)`; zero leaves a node
            unstimulated.
        name: How `simulate(parameters=...)` refers to the stimulus, to override its values;
            without one, they keep the values given here. Unique in the network, among the
            names of its subnetworks and connections too.
    """

    # A train without end is held as an infinite count.
    unbounded = ("count",)

    def __init__(
        self,
        port: PortName,
        *,
        amplitude: ArrayLike,
        onset: ArrayLike,
        duration: ArrayLike,
        period: ArrayLike | None = None,
        count: int | None = None,
        weights: ArrayLike = 1.0,
        name: str | None = None,
    ) -> None:
        parameters: dict[str, ArrayLike] = {
            "amplitude": amplitude,
            "onset": onset,
            "duration": duration,
        }
        self.periodic = period is not None
        if period is not None:
            if count is not None and (
                isinstance(count, bool) or not isinstance(count, int) or count < 0
            ):
                raise ConfigurationError(
                    f"Pulse('{port}'): count must be a non-negative integer, got {count!r}"
                )
            parameters["period"] = period
            parameters["count"] = math.inf if count is None else float(count)
        elif count is not None:
            raise ConfigurationError(f"Pulse('{port}'): count= goes with period=")
        self.param_spec = MappingProxyType({name: ParamSpec() for name in parameters})
        super().__init__(port, weights=weights, parameters=parameters, name=name)
        if (self._parameters["duration"] < 0).any():
            raise ConfigurationError(f"{self._label}: duration must be non-negative")
        if self.periodic and (self._parameters["period"] <= 0).any():
            raise ConfigurationError(f"{self._label}: period must be positive")

    def value(self, t: Array, theta: Theta) -> Array:
        onset, duration = theta["onset"], theta["duration"]
        since = t - onset
        tol = edge_tolerance(t, onset)
        started = since >= -tol
        if self.periodic:
            period = theta["period"]
            ratio = since / period
            n = jnp.floor(ratio + edge_tolerance(ratio))  # the pulse this time belongs to
            local = since - n * period
            on = started & (n < theta["count"]) & (local < duration - tol)
        else:
            on = started & (since < duration - tol)
        return jnp.where(on, theta["amplitude"], jnp.zeros_like(theta["amplitude"]))


class Sinusoid(Stimulus):
    """`amplitude * sin(2 pi frequency t + phase)`, with `t` on the simulation clock.

    Args:
        port: The input port driven.
        amplitude: In the units of the port; a scalar or `(size,)`.
        frequency: In Hz, cycles per second; a scalar or `(size,)`.
        phase: In radians, at `t = 0`; a scalar or `(size,)`.
        weights: The weight of each node, a scalar or `(size,)`; zero leaves a node
            unstimulated.
        name: How `simulate(parameters=...)` refers to the stimulus, to override its values;
            without one, they keep the values given here. Unique in the network, among the
            names of its subnetworks and connections too.
    """

    param_spec = MappingProxyType(
        {
            "amplitude": ParamSpec(),
            "frequency": ParamSpec(units="Hz"),
            "phase": ParamSpec(default=0.0, units="rad"),
        }
    )

    def __init__(
        self,
        port: PortName,
        *,
        amplitude: ArrayLike,
        frequency: ArrayLike,
        phase: ArrayLike = 0.0,
        weights: ArrayLike = 1.0,
        name: str | None = None,
    ) -> None:
        super().__init__(
            port,
            weights=weights,
            parameters={"amplitude": amplitude, "frequency": frequency, "phase": phase},
            name=name,
        )

    def value(self, t: Array, theta: Theta) -> Array:
        # Hz against a clock in ms.
        return theta["amplitude"] * jnp.sin(2e-3 * jnp.pi * theta["frequency"] * t + theta["phase"])
