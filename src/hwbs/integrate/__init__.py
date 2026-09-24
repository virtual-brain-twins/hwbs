"""Integration methods, by the names `Subnetwork(method=...)` accepts."""

from collections.abc import Mapping
from types import MappingProxyType

from hwbs.integrate.base import Stepper
from hwbs.integrate.deterministic import euler, heun

STEPPERS: Mapping[str, Stepper] = MappingProxyType({"euler": euler, "heun": heun})

__all__ = ["STEPPERS", "Stepper", "euler", "heun"]
