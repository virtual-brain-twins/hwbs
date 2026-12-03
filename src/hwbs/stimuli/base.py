"""The stimulus base and `Function`: s_{i,m}(t) = weights_i * f(t; theta_i) on one input port.

A stimulus is a description, as a model is: it names its port and holds the values given for
its parameters, and knows nothing of the subnetwork until `Subnetwork.set_stimuli` resolves it
against its size and time step. The values then live in `Params`, so overriding them through
`simulate(parameters=...)` recompiles nothing. The stimulus object itself enters the static
plan, hashed by identity as a model is.

A time-course stimulus implements `value(t, theta)`. For a `per_node` one it is written for one
node, `theta` holding scalars, and is vmapped over the nodes in `network/compile.py`; otherwise
it is called once for the whole subnetwork and returns a scalar or a `(size,)` array.

Time is the simulation clock, in ms: `t = 0` at the start of the recording of the run begun
from `init=`, negative through its warm-up, and continued by a run continued from `state=`.
Inside the loop it is an integer count of base ticks, converted once per step to the float `t`
nearest the exact grid time (`timegrid.tick_time`). A time given as a decimal and compared with
`t` directly therefore decides exactly; arithmetic on `t` first, such as `t - onset < duration`,
does not, which is why the library stimuli compare with a tolerance (`edge_tolerance`).
"""

from collections.abc import Callable, Mapping
from fractions import Fraction
from types import MappingProxyType
from typing import TYPE_CHECKING, Any

import jax
import jax.numpy as jnp
import numpy as np

from hwbs.connectivity.delays import SNAP_ULPS
from hwbs.errors import ConfigurationError
from hwbs.models.base import ParamSpec
from hwbs.models.params import resolve_parameters
from hwbs.typing import Array, ArrayLike, PortName, Theta

if TYPE_CHECKING:
    from hwbs.network.subnetwork import Subnetwork


class Stimulus:
    """A known signal added to one input port, before the port's `set_post`.

    Node `i` receives `weights[i] * f_i(t)`, summed with every coupling into the port. The
    concrete stimuli are `Constant`, `Pulse`, `Sinusoid`, `TimeSeries` and `Function`; attach
    them with `Subnetwork.set_stimuli`. A stimulus object belongs to one subnetwork. Given a
    `name`, its values can be overridden through `simulate(parameters={name: ...})`.
    """

    # Declared per class, or per instance for a `Function`: the time-course parameters.
    param_spec: Mapping[str, ParamSpec] = MappingProxyType({})
    # Whether `value` is written for one node (vmapped) or for the whole subnetwork.
    per_node: bool = True
    # Parameters that may be +inf, such as the count of an endless pulse train.
    unbounded: tuple[str, ...] = ()

    def __init__(
        self,
        port: PortName,
        *,
        weights: ArrayLike = 1.0,
        parameters: Mapping[str, ArrayLike] | None = None,
        name: str | None = None,
    ) -> None:
        if not isinstance(port, str) or not port:
            raise ConfigurationError(
                f"{type(self).__name__}: port must be an input port name, got {port!r}"
            )
        if name is not None and (not isinstance(name, str) or not name):
            raise ConfigurationError(
                f"{type(self).__name__}('{port}'): name must be a non-empty string, got {name!r}"
            )
        self._port = port
        self._name = name
        self._weights = _per_node_value(weights, f"{self._label}: weights")
        self._parameters = {
            name: _per_node_value(v, f"{self._label}: {name}", name in self.unbounded)
            for name, v in (parameters or {}).items()
        }
        # The subnetwork it is attached to; one at most, so that its name names one stimulus.
        self._owner: Subnetwork | None = None

    @property
    def _label(self) -> str:
        return repr(self)

    @property
    def name(self) -> str | None:
        """How `simulate(parameters=...)` refers to the stimulus; None if it was given none."""
        return self._name

    @property
    def port(self) -> PortName:
        """The input port driven."""
        return self._port

    @property
    def weights(self) -> np.ndarray:
        """The weight of each node, as given: a scalar or `(size,)`."""
        return self._weights

    @property
    def parameters(self) -> Mapping[str, np.ndarray]:
        """The time-course parameters, as given: each a scalar or `(size,)`."""
        return MappingProxyType(self._parameters)

    def value(self, t: Array, theta: Theta) -> Array:
        """The time course `f` at time `t` (ms on the simulation clock)."""
        raise NotImplementedError(f"{type(self).__name__} does not implement value()")

    def _resolve(self, size: int, dt: Fraction, where: str) -> "Resolved":
        """Check against a subnetwork of `size` nodes stepping at `dt`, and resolve the values
        to `(size,)` arrays."""
        weights = _broadcast(self._weights, size, f"{where}: weights")
        theta = resolve_parameters(self.param_spec, self._parameters, size, where)
        self._check_value(size, where)
        return Resolved(weights=weights, theta=theta, values=None)

    def _check_value(self, size: int, where: str) -> None:
        """Trace `value` abstractly, so a shape bug is reported by name here rather than deep
        inside the scan."""
        t = jax.ShapeDtypeStruct((), jnp.result_type(float))
        theta = {name: jax.ShapeDtypeStruct((), t.dtype) for name in self.param_spec}
        out = jax.eval_shape(self.value, t, theta)
        shape = getattr(out, "shape", None)
        allowed = [()] if self.per_node else [(), (size,)]
        if shape not in allowed:
            spelled = "a scalar, for one node" if self.per_node else f"a scalar or ({size},)"
            raise ConfigurationError(
                f"{where}: the stimulus returns shape {shape}; expected {spelled}"
            )

    def __repr__(self) -> str:
        name = "" if self._name is None else f", name='{self._name}'"
        return f"{type(self).__name__}('{self._port}'{name})"


class Resolved:
    """A stimulus resolved against its subnetwork: what goes into `Params`."""

    def __init__(
        self, weights: np.ndarray, theta: Mapping[str, np.ndarray], values: np.ndarray | None
    ) -> None:
        self.weights = weights
        self.theta = dict(theta)
        self.values = values


class Function(Stimulus):
    """A stimulus given as a function of time: the direct form of s(t).

    Args:
        port: The input port driven.
        f: `f(t)`, or `f(t, p)` with `parameters`; `t` is the time in ms on the simulation
            clock, `t = 0` at the start of the recording. `f(t)` returns a scalar, which every
            node receives, or a `(size,)` array, one value per node. `f(t, p)` is written for
            one node: `p` maps each name of `parameters` to that node's scalar, and it returns a
            scalar. It must be JAX-traceable, and hashable, as functions are: it is part of the
            compiled plan, so arrays it closes over are compile-time constants. Anything meant
            to change between runs goes in `parameters`. Comparing `t` with a time given
            directly (`t >= 200.0`) is exact on the grid; arithmetic on `t` first is not, and
            `Pulse` handles such edges.
        parameters: Per-node parameters of `f(t, p)` by name: a scalar broadcasts over the
            nodes, a `(size,)` array gives one value per node. They can be overridden through
            `simulate(parameters=...)`, swept with `vmap` and differentiated with `grad`.
        weights: The weight of each node, a scalar or `(size,)`; zero leaves a node
            unstimulated.
        name: How `simulate(parameters=...)` refers to the stimulus, to override its values;
            without one, they keep the values given here. Unique in the network, among the
            names of its subnetworks and connections too.
    """

    def __init__(
        self,
        port: PortName,
        f: Callable[..., Any],
        *,
        parameters: Mapping[str, ArrayLike] | None = None,
        weights: ArrayLike = 1.0,
        name: str | None = None,
    ) -> None:
        if not callable(f):
            raise TypeError(f"Function('{port}'): f must be callable, got {type(f).__name__}")
        try:
            hash(f)
        except TypeError:
            raise TypeError(
                f"Function('{port}'): f must be hashable, as functions are; it is part of the "
                "compiled plan"
            ) from None
        if parameters is not None and not isinstance(parameters, Mapping):
            raise TypeError(
                f"Function('{port}'): parameters must be a dict, got {type(parameters).__name__}"
            )
        self._f = f
        self.per_node = parameters is not None
        self.param_spec = MappingProxyType({name: ParamSpec() for name in parameters or {}})
        super().__init__(port, weights=weights, parameters=parameters, name=name)

    def value(self, t: Array, theta: Theta) -> Array:
        return self._f(t, theta) if self.per_node else self._f(t)


def edge_tolerance(t: Array, *times: Array) -> Array:
    """How far apart, in ms, two times may lie and still be taken as the same grid point: the
    rule of `connectivity/delays.py`, a few ulp of the largest magnitude involved."""
    scale = jnp.maximum(jnp.abs(t), 1.0)
    for other in times:
        scale = jnp.maximum(scale, jnp.abs(other))
    return SNAP_ULPS * jnp.finfo(jnp.result_type(t)).eps * scale


def _per_node_value(value: ArrayLike, where: str, unbounded: bool = False) -> np.ndarray:
    """A value as given -- a scalar or a 1-D array, one entry per node -- checked to be finite
    (or +inf, where `unbounded`). Its length is checked against the subnetwork's size when it
    is attached."""
    array = np.array(value, dtype=np.float64)
    if array.ndim > 1:
        raise ConfigurationError(
            f"{where} has shape {array.shape}; expected a scalar or one value per node"
        )
    if not np.all(np.isfinite(array) | (unbounded & (array == np.inf))):
        raise ConfigurationError(f"{where} must be finite")
    array.flags.writeable = False
    return array


def _broadcast(value: np.ndarray, size: int, where: str) -> np.ndarray:
    if value.ndim == 0:
        out = np.full(size, float(value))
    elif value.shape != (size,):
        raise ConfigurationError(f"{where} has shape {value.shape}; expected a scalar or ({size},)")
    else:
        out = value.copy()
    out.flags.writeable = False
    return out
