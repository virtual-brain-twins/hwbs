"""pi^c: a selection of output ports plus a linear reduction across them.

Held as port indices plus, unless the ports are kept apart, one coefficient per port -- rather
than as a dense vector over all output ports -- so that selecting a port is an exact gather
rather than a multiplication by one that a GPU may carry out at reduced precision.

A connection's pi^c is scalar-valued. A monitor reuses the same machinery with one more option,
`'none'`, which keeps each port as its own channel.
"""

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

import jax.numpy as jnp

from hwbs.errors import ConfigurationError, PortError
from hwbs.typing import Array, PortName

type Reduction = Literal["sum", "mean"] | Sequence[float]
"""How several ports combine into one value: `'sum'`, `'mean'`, or one coefficient per port
for their weighted sum. A connection's `reduce_ports`; a monitor's also accepts `'none'`
(`ReducePorts`)."""


@dataclass(frozen=True)
class PortSelection:
    """Resolved `reduce_ports`: which output ports, and how they combine."""

    indices: tuple[int, ...]
    coefficients: tuple[float, ...] | None  # None keeps each port as its own channel

    @property
    def n_channels(self) -> int:
        return len(self.indices) if self.coefficients is None else 1


def port_names(ports: PortName | Sequence[PortName]) -> tuple[PortName, ...]:
    """One name or several, validated on their own, before any model is known."""
    names = (ports,) if isinstance(ports, str) else tuple(ports)
    if not names:
        raise ConfigurationError("at least one port must be named")
    for name in names:
        if not isinstance(name, str):
            raise ConfigurationError(f"port names must be strings, got {name!r}")
    duplicates = sorted({n for n in names if names.count(n) > 1})
    if duplicates:
        raise ConfigurationError(f"port(s) {duplicates} named more than once")
    return names


def normalize(
    ports: PortName | Sequence[PortName],
    reduce_ports: str | Sequence[float],
    *,
    allow_none: bool,
) -> tuple[tuple[PortName, ...], str | tuple[float, ...]]:
    """Validate `ports` and `reduce_ports` together; `'none'` only where `allow_none`."""
    names = port_names(ports)
    if isinstance(reduce_ports, str):
        allowed = ("none", "sum", "mean") if allow_none else ("sum", "mean")
        if reduce_ports not in allowed:
            spelled = ", ".join(f"'{a}'" for a in allowed)
            raise ConfigurationError(
                f"reduce_ports must be {spelled} or a sequence of coefficients, "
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


def resolve(
    ports: tuple[PortName, ...],
    reduce_ports: str | tuple[float, ...],
    output_ports: tuple[PortName, ...],
    where: str,
) -> PortSelection:
    """Resolve normalized port names against a model's output ports."""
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
    """`(..., d_y)` observables -> `(..., n_channels)`."""
    picked = y[..., jnp.asarray(selection.indices)]
    if selection.coefficients is None:
        return picked
    weights = jnp.asarray(selection.coefficients, dtype=y.dtype)
    return jnp.sum(picked * weights, axis=-1, keepdims=True)


def reduce(selection: PortSelection, y: Array) -> Array:
    """A scalar-valued pi: `(..., d_y)` observables -> `(...)`.

    Term by term, in the order the ports were named, so that a single port is the exact value
    rather than the result of a reduction.
    """
    assert selection.coefficients is not None, "a connection's pi_src is scalar-valued"
    terms = (c * y[..., i] for i, c in zip(selection.indices, selection.coefficients, strict=True))
    total = next(terms)
    for term in terms:
        total = total + term
    return total
