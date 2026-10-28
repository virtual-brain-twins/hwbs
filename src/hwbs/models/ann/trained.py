"""What the model types of trained models share (docs/trained_model_format.md §4, §5.2, §10): the
interface given by the columns, the intrinsic `dt`, and the scaling between physical units and
the network's own.

Scaling happens inside `step` and `observe`, so ports, theta and the input-noise amplitude are
all in physical units, as modeling.md requires.
"""

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from fractions import Fraction
from types import MappingProxyType
from typing import Any, ClassVar

import jax.numpy as jnp
import numpy as np

from hwbs.errors import ConfigurationError
from hwbs.models.ann.layers import constant, label
from hwbs.models.base import DiscreteModel, ParamSpec
from hwbs.timegrid import as_time
from hwbs.typing import Array, ArrayLike, Theta, Time

TRANSFORMS = ("identity", "exp")


@dataclass(frozen=True)
class Column:
    """One named scalar quantity of a model's interface, in physical units (§4): an input port,
    an output port or a parameter. `min` and `max` are the range of the training data, for
    inputs and parameters; a parameter's range becomes its `ParamSpec.range`."""

    name: str
    units: str = ""
    min: float | None = None
    max: float | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name:
            raise ConfigurationError(
                f"a column's name must be a non-empty string, got {self.name!r}"
            )
        if not isinstance(self.units, str):
            raise ConfigurationError(f"column '{self.name}': units must be a string")
        for bound in ("min", "max"):
            value = getattr(self, bound)
            if value is None:
                continue
            if isinstance(value, bool) or not isinstance(value, int | float | np.number):
                raise ConfigurationError(f"column '{self.name}': {bound} must be a number")
            if not math.isfinite(value):
                raise ConfigurationError(f"column '{self.name}': {bound} must be finite")
            object.__setattr__(self, bound, float(value))
        if self.min is not None and self.max is not None and self.min > self.max:
            raise ConfigurationError(f"column '{self.name}' has min {self.min} > max {self.max}")


@dataclass(frozen=True, eq=False, init=False)
class Scaling:
    """An elementwise affine map between physical units and the network's (§5.2): inputs and
    parameters enter as `(v - mu) / sd`, and the network's observables leave as `mu + sd o`.
    `mu` and `sd` are 1-D, of the same size, and `sd` is positive."""

    mu: np.ndarray
    sd: np.ndarray
    name: str = field(repr=False)

    def __init__(self, mu: ArrayLike, sd: ArrayLike, *, name: str = "") -> None:
        object.__setattr__(self, "name", name)
        mu = constant(mu, label(self, name, "mu"), 1)
        sd = constant(sd, label(self, name, "sd"), 1)
        if sd.shape != mu.shape:
            raise ConfigurationError(
                f"{label(self, self.name, 'mu')} has shape {mu.shape}, but "
                f"{label(self, self.name, 'sd')} has {sd.shape}; expected the same"
            )
        if np.any(sd <= 0):
            raise ConfigurationError(
                f"{label(self, self.name, 'sd')} has entries that are not positive"
            )
        object.__setattr__(self, "mu", mu)
        object.__setattr__(self, "sd", sd)

    @classmethod
    def identity(cls, size: int) -> "Scaling":
        return cls(np.zeros(size), np.ones(size))

    @property
    def size(self) -> int:
        return self.mu.shape[0]

    def scale(self, v: Array) -> Array:
        """Physical units -> the network's: `(v - mu) / sd`."""
        return (v - jnp.asarray(self.mu, v.dtype)) / jnp.asarray(self.sd, v.dtype)

    def unscale(self, o: Array) -> Array:
        """The network's units -> physical: `mu + sd o`."""
        return jnp.asarray(self.mu, o.dtype) + jnp.asarray(self.sd, o.dtype) * o


type ColumnLike = Column | str


class TrainedModel(DiscreteModel):
    """A trained model of one of the types of the trained-model format, `MODEL` its `model`
    string. The constructor of each subclass takes its parts; `from_file` reads them from a
    file. This base holds the interface and the scaling, which every type has."""

    MODEL: ClassVar[str]
    additive_ports: Mapping[str, str] = MappingProxyType({})  # the state is latent

    def __init__(
        self,
        *,
        dt: Time,
        inputs: Sequence[ColumnLike],
        parameters: Sequence[ColumnLike],
        observables: Sequence[ColumnLike],
        input_scaling: Scaling | None,
        parameter_scaling: Scaling | None,
        observable_scaling: Scaling | None,
        observable_transform: Sequence[str] | None,
    ) -> None:
        self._dt: Fraction = as_time(dt, f"{self._label}: dt")
        self.inputs = self._columns(inputs, "input")
        self.parameters = self._columns(parameters, "parameter")
        self.observables = self._columns(observables, "observable")
        if not self.observables:
            raise self._error("there are no observables; a model has one at least")
        ranged = [c.name for c in self.observables if c.min is not None or c.max is not None]
        if ranged:
            raise self._error(
                f"observable(s) {ranged} have a range; ranges are for inputs and parameters"
            )

        self.input_ports = tuple(c.name for c in self.inputs)
        self.output_ports = tuple(c.name for c in self.observables)
        self.param_spec = MappingProxyType(
            {
                c.name: ParamSpec(
                    default=None,
                    units=c.units,
                    range=(
                        -math.inf if c.min is None else c.min,
                        math.inf if c.max is None else c.max,
                    ),
                )
                for c in self.parameters
            }
        )

        self.input_scaling = self._scaling(input_scaling, "input_scaling", self.inputs, "d_I")
        self.parameter_scaling = self._scaling(
            parameter_scaling, "parameter_scaling", self.parameters, "d_θ"
        )
        self.observable_scaling = self._scaling(
            observable_scaling, "observable_scaling", self.observables, "d_y"
        )
        d_y = len(self.observables)
        transform = ("identity",) * d_y if observable_transform is None else observable_transform
        self.observable_transform = tuple(str(t) for t in transform)
        if len(self.observable_transform) != d_y:
            raise self._error(
                f"observable_transform has {len(self.observable_transform)} entries; expected "
                f"one per observable, {d_y}"
            )
        unknown = sorted({t for t in self.observable_transform if t not in TRANSFORMS})
        if unknown:
            raise self._error(
                f"unknown observable transform(s) {unknown}; known are {list(TRANSFORMS)}"
            )
        self._exp = np.array([t == "exp" for t in self.observable_transform], dtype=bool)

        # What a file adds; a model built from its parts has neither.
        self.provenance: Mapping[str, Any] = MappingProxyType({})
        self.reference: Mapping[str, np.ndarray] = MappingProxyType({})

    @property
    def dt(self) -> float:  # pyright: ignore[reportIncompatibleVariableOverride]
        """The training sampling interval in ms. Held exactly by the subnetwork; this is its
        nearest float."""
        return float(self._dt)

    @property
    def _label(self) -> str:
        return type(self).__name__

    def _error(self, message: str) -> ConfigurationError:
        return ConfigurationError(f"{self._label}: {message}")

    def _set_state(self, names: Sequence[str]) -> None:
        """Declare the state variables, once the subclass knows them."""
        self.state_vars = tuple(names)
        # set_state_noise reads a name as an input port before a state variable (§10).
        clash = sorted(set(self.input_ports) & set(self.state_vars))
        if clash:
            raise self._error(
                f"input(s) {clash} are named like state variables of the model, which would make "
                "set_state_noise ambiguous"
            )

    def _columns(self, columns: Sequence[ColumnLike], group: str) -> tuple[Column, ...]:
        checked = tuple(Column(c) if isinstance(c, str) else c for c in columns)
        if not all(isinstance(c, Column) for c in checked):
            raise self._error(f"the {group}s must be Columns or names")
        names = [c.name for c in checked]
        duplicates = sorted({n for n in names if names.count(n) > 1})
        if duplicates:
            raise self._error(f"repeated {group} name(s) {duplicates}")
        return checked

    def _scaling(
        self, scaling: Scaling | None, what: str, columns: tuple[Column, ...], symbol: str
    ) -> Scaling:
        if scaling is None:
            return Scaling.identity(len(columns))
        if scaling.size != len(columns):
            raise self._error(
                f"{what} has size {scaling.size}; expected {symbol} = {len(columns)}, one per "
                f"{what.removesuffix('_scaling')}"
            )
        return scaling

    def _cell_input(self, u: Array, theta: Theta, like: Array) -> Array:
        """`[I~, theta~]`: inputs and parameters z-scored (§5.2)."""
        dtype = like.dtype
        if self.param_spec:
            th = jnp.stack([jnp.asarray(theta[name], dtype=dtype) for name in self.param_spec])
        else:
            th = jnp.zeros((0,), dtype=dtype)
        return jnp.concatenate([self.input_scaling.scale(u), self.parameter_scaling.scale(th)])

    def _output(self, o: Array) -> Array:
        """`y = T(mu + sd o)` (§5.2)."""
        y = self.observable_scaling.unscale(o)
        if not self._exp.any():
            return y
        if self._exp.all():
            return jnp.exp(y)
        # exp on the identity components too could overflow, and a NaN gradient would follow it
        # through the where.
        exp = jnp.asarray(self._exp)
        return jnp.where(exp, jnp.exp(jnp.where(exp, y, 0.0)), y)

    def __repr__(self) -> str:
        return (
            f"{self._label}(dt={self.dt}, d_x={len(self.state_vars)}, "
            f"inputs={list(self.input_ports)}, outputs={list(self.output_ports)}, "
            f"parameters={list(self.param_spec)})"
        )
