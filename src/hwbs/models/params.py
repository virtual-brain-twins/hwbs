"""Named per-node parameters -> arrays, with broadcasting."""

import warnings
from collections.abc import Mapping

import numpy as np

from hwbs.errors import ConfigurationError, ParameterRangeWarning
from hwbs.models.base import ParamSpec
from hwbs.typing import ArrayLike


def resolve_parameters(
    spec: Mapping[str, ParamSpec],
    given: Mapping[str, ArrayLike],
    size: int,
    where: str,
) -> dict[str, np.ndarray]:
    """Resolve user-supplied parameters against a model's spec, one `(size,)` array each.

    Scalars broadcast over nodes; arrays must be `(size,)`; omitted parameters take their
    default, and a parameter without one is an error. `where` prefixes error messages.
    """
    unknown = sorted(set(given) - set(spec))
    if unknown:
        raise ConfigurationError(
            f"{where}: unknown parameter(s) {unknown}; the model has {sorted(spec)}"
        )

    resolved: dict[str, np.ndarray] = {}
    missing: list[str] = []
    for name, param in spec.items():
        if name in given:
            value = np.asarray(given[name], dtype=np.float64)
            if value.ndim == 0:
                value = np.full(size, value)
            elif value.shape != (size,):
                raise ConfigurationError(
                    f"{where}: parameter '{name}' has shape {value.shape}; expected a scalar "
                    f"or ({size},)"
                )
            else:
                value = value.copy()
        elif param.default is not None:
            value = np.full(size, param.default, dtype=np.float64)
        else:
            missing.append(name)
            continue
        value.flags.writeable = False
        resolved[name] = value

    if missing:
        raise ConfigurationError(f"{where}: required parameter(s) {missing} not given")
    return resolved


def warn_out_of_range(
    spec: Mapping[str, ParamSpec], values: Mapping[str, np.ndarray], where: str
) -> None:
    """Warn about parameter values outside the range the model declares as meaningful."""
    for name, value in values.items():
        lo, hi = spec[name].range
        outside = np.flatnonzero((value < lo) | (value > hi))
        if outside.size:
            nodes = outside.tolist()
            shown = nodes if len(nodes) <= 5 else [*nodes[:5], "..."]
            warnings.warn(
                f"{where}: parameter '{name}' lies outside [{lo}, {hi}] at node(s) {shown}",
                ParameterRangeWarning,
                stacklevel=4,
            )
