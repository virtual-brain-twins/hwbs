"""`reduce_ports`: selection of output ports plus a linear reduction across them.

The reduction acts across ports, never across nodes. It is held as port indices plus, unless
the ports are kept apart, one coefficient per port -- rather than as a dense matrix over all
output ports -- so that selecting a port is an exact gather rather than a multiplication by one
that a GPU may carry out at reduced precision.
"""

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

import jax.numpy as jnp

from hwbs.errors import ConfigurationError, PortError
from hwbs.typing import Array, PortName

type ReducePorts = Literal["none", "sum", "mean"] | Sequence[float]


@dataclass(frozen=True)
class PortSelection:
    """Resolved `reduce_ports`: which output ports, and how they combine."""

    indices: tuple[int, ...]
    coefficients: tuple[float, ...] | None  # None keeps each port as its own channel

    @property
    def n_channels(self) -> int:
        return len(self.indices) if self.coefficients is None else 1


def normalize(
    ports: PortName | Sequence[PortName], reduce_ports: ReducePorts
) -> tuple[tuple[PortName, ...], str | tuple[float, ...]]:
    """Validate `ports` and `reduce_ports` on their own, before any model is known."""
    names = (ports,) if isinstance(ports, str) else tuple(ports)
    if not names:
        raise ConfigurationError("at least one port must be named")
    for name in names:
        if not isinstance(name, str):
            raise ConfigurationError(f"port names must be strings, got {name!r}")
    duplicates = sorted({n for n in names if names.count(n) > 1})
    if duplicates:
        raise ConfigurationError(f"port(s) {duplicates} named more than once")

    if isinstance(reduce_ports, str):
        if reduce_ports not in ("none", "sum", "mean"):
            raise ConfigurationError(
                f"reduce_ports must be 'none', 'sum', 'mean' or a sequence of coefficients, "
                f"got '{reduce_ports}'"
            )
        return names, reduce_ports
    coefficients = tuple(float(c) for c in reduce_ports)
    if len(coefficients) != len(names):
        raise ConfigurationError(
            f"reduce_ports gives {len(coefficients)} coefficient(s) for {len(names)} port(s) "
            f"{list(names)}"
        )
    return names, coefficients


def n_channels(ports: tuple[PortName, ...], reduce_ports: str | tuple[float, ...]) -> int:
    return len(ports) if reduce_ports == "none" else 1


def resolve(
    ports: tuple[PortName, ...],
    reduce_ports: str | tuple[float, ...],
    output_ports: tuple[PortName, ...],
    where: str,
) -> PortSelection:
    """Resolve port names against a model's output ports."""
    unknown = [p for p in ports if p not in output_ports]
    if unknown:
        raise PortError(f"{where}: {unknown} not among the output ports {list(output_ports)}")
    indices = tuple(output_ports.index(p) for p in ports)
    match reduce_ports:
        case "none":
            coefficients = None
        case "sum":
            coefficients = (1.0,) * len(ports)
        case "mean":
            coefficients = (1.0 / len(ports),) * len(ports)
        case str():
            raise AssertionError(f"unnormalized reduce_ports {reduce_ports!r}")
        case _:
            coefficients = reduce_ports
    return PortSelection(indices, coefficients)


def apply(selection: PortSelection, y: Array) -> Array:
    """`(n_nodes, d_o)` observables -> `(n_nodes, n_channels)`."""
    picked = y[:, jnp.asarray(selection.indices)]
    if selection.coefficients is None:
        return picked
    weights = jnp.asarray(selection.coefficients, dtype=y.dtype)
    return jnp.sum(picked * weights, axis=-1, keepdims=True)
