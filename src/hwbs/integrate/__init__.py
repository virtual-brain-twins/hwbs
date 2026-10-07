"""Integration methods, by the names `Subnetwork(method=...)` accepts."""

from collections.abc import Mapping
from types import MappingProxyType

from hwbs.integrate.base import Stepper
from hwbs.integrate.deterministic import euler, heun, rk4
from hwbs.integrate.discrete import discrete
from hwbs.integrate.stochastic import euler_maruyama, heun_stochastic

STEPPERS: Mapping[str, Stepper] = MappingProxyType(
    {
        "euler": euler,
        "heun": heun,
        "rk4": rk4,
        "euler_maruyama": euler_maruyama,
        "heun_stochastic": heun_stochastic,
    }
)

# The methods that can carry state noise.
STOCHASTIC = frozenset({"euler_maruyama", "heun_stochastic"})

# A deterministic method given noise is rejected rather than promoted (design.md §4.5); this is
# what the error suggests instead.
STOCHASTIC_COUNTERPART: Mapping[str, str] = MappingProxyType(
    {"euler": "euler_maruyama", "heun": "heun_stochastic"}
)

__all__ = [
    "STEPPERS",
    "STOCHASTIC",
    "STOCHASTIC_COUNTERPART",
    "Stepper",
    "discrete",
    "euler",
    "euler_maruyama",
    "heun",
    "heun_stochastic",
    "rk4",
]
