"""Model protocols (design.md §4.1).

A model is a description: its dynamics, its observation function, and the names of its state
variables, ports and parameters. It knows nothing of node counts, integration methods,
connectivity, noise or monitors -- those belong to the subnetwork.

Every model function is written for a single node: `x` is `(d_x,)`, `u` is `(d_I,)`, and each
entry of `theta` is a scalar. Batching over nodes happens elsewhere.

Models are hashed by identity. A model instance ends up inside the static plan of a jitted
simulation, so reusing one instance is what lets repeated simulations share a compilation.
"""

import math
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Protocol, runtime_checkable

from hwbs.errors import ConfigurationError
from hwbs.typing import Array, Theta, Time


@dataclass(frozen=True)
class ParamSpec:
    """What a model declares about one entry of theta.

    `default` of `None` makes the parameter required. `range` is advisory: `configure()` warns
    about values outside it, but does not reject them.
    """

    default: float | None = None
    units: str = ""
    range: tuple[float, float] = (-math.inf, math.inf)


@runtime_checkable
class ContinuousModel(Protocol):
    """A continuous-time model, dx/dt = f(x, theta, u), y = g(x, theta).

    To write one, subclass and declare `state_vars`, `input_ports`, `output_ports` (the
    observables y) and `param_spec` (`{name: ParamSpec}`), then implement `dfun` and `observe`
    for a single node: `x` is `(n_state,)`, `u` is `(n_input_ports,)`, and each entry of
    `theta` is a scalar. They must be JAX-traceable. Batching over nodes, integration, noise
    and coupling are applied around them.
    """

    state_vars: tuple[str, ...]
    input_ports: tuple[str, ...]
    output_ports: tuple[str, ...]
    param_spec: Mapping[str, ParamSpec]

    def dfun(self, x: Array, theta: Theta, u: Array) -> Array: ...

    def observe(self, x: Array, theta: Theta) -> Array: ...

    @property
    def n_state(self) -> int:
        return len(self.state_vars)

    @property
    def n_input_ports(self) -> int:
        return len(self.input_ports)

    @property
    def n_output_ports(self) -> int:
        return len(self.output_ports)


@runtime_checkable
class DiscreteModel(Protocol):
    """A discrete-time model, x_{k+1} = F(x_k, theta, I_k), y_k = g(x_k, theta), with an
    intrinsic time step `dt` in ms.

    Declared like a `ContinuousModel`, with `step` in place of `dfun`. A model whose `F` draws
    sets `stochastic = True` and `n_eps`, and is given that many standard normals per node and
    step as `eps`; otherwise `eps` is None.
    """

    state_vars: tuple[str, ...]
    input_ports: tuple[str, ...]
    output_ports: tuple[str, ...]
    param_spec: Mapping[str, ParamSpec]
    dt: Time  # intrinsic, read-only, ms
    # Whether F draws. A model that does is given the step's `n_eps` standard normals per node,
    # drawn by the loop with the rest of the noise; one that does not is given None, so a
    # deterministic network carries no PRNG machinery at all (design.md §4.5). Normals rather
    # than a key: with a key the model would draw for itself, per node and step, and so pay the
    # per-step cost that drawing in blocks removes. Non-Gaussian draws would bring a key back.
    stochastic: bool = False
    n_eps: int = 0

    def step(self, x: Array, theta: Theta, u: Array, eps: Array | None) -> Array: ...

    def observe(self, x: Array, theta: Theta) -> Array: ...

    @property
    def n_state(self) -> int:
        return len(self.state_vars)

    @property
    def n_input_ports(self) -> int:
        return len(self.input_ports)

    @property
    def n_output_ports(self) -> int:
        return len(self.output_ports)


def validate_model(model: ContinuousModel | DiscreteModel) -> None:
    """Check that a model's declarations are internally consistent."""
    label = type(model).__name__
    for attr in ("state_vars", "input_ports", "output_ports", "param_spec"):
        if not hasattr(model, attr):
            raise ConfigurationError(f"model {label} does not declare {attr}")

    if not model.state_vars:
        raise ConfigurationError(f"model {label} declares no state variables")
    for attr in ("state_vars", "input_ports", "output_ports"):
        names: tuple[str, ...] = getattr(model, attr)
        duplicates = sorted({n for n in names if names.count(n) > 1})
        if duplicates:
            raise ConfigurationError(f"model {label} repeats {attr} {duplicates}")

    if isinstance(model, DiscreteModel):
        n_eps = model.n_eps
        if isinstance(n_eps, bool) or not isinstance(n_eps, int) or n_eps < 0:
            raise ConfigurationError(
                f"model {label}: n_eps must be a non-negative integer, got {n_eps!r}"
            )
        if model.stochastic and n_eps == 0:
            raise ConfigurationError(
                f"model {label} is stochastic but takes no normals per step (n_eps = 0)"
            )

    for name, spec in model.param_spec.items():
        if not isinstance(spec, ParamSpec):
            raise ConfigurationError(f"model {label}: param_spec['{name}'] is not a ParamSpec")
