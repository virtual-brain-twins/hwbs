"""The compiled plan (static) and parameters (dynamic), design.md §2.

`Plan` and everything in it is a static argument to the jitted runtime: frozen, hashable, and
holding no arrays. What sorts a quantity into it is what `jit` must specialize on. `Params` is
a pytree, so the runtime can be differentiated and vmapped with respect to it without
recompiling.
"""

from dataclasses import dataclass
from fractions import Fraction
from typing import TYPE_CHECKING

import jax

from hwbs.integrate import Stepper
from hwbs.monitors.select import PortSelection
from hwbs.typing import Array

if TYPE_CHECKING:
    from hwbs.network.compile import NodeBatched


@dataclass(frozen=True)
class MonitorPlan:
    selection: PortSelection


@dataclass(frozen=True)
class SubnetPlan:
    name: str
    size: int
    dt: Fraction
    ticks: int  # m_S: base ticks per step of this subnetwork
    dynamics: "NodeBatched"
    stepper: Stepper
    monitors: tuple[MonitorPlan, ...]

    @property
    def n_state(self) -> int:
        return len(self.dynamics.model.state_vars)

    @property
    def n_inputs(self) -> int:
        return len(self.dynamics.model.input_ports)


@dataclass(frozen=True)
class NetworkPlan:
    """The structural plan: everything `configure()` fixes without a run length."""

    dt_base: Fraction
    superstep: int  # L, in base ticks
    subnets: tuple[SubnetPlan, ...]  # in declaration order, which is the order of `Result`

    @property
    def superstep_ms(self) -> Fraction:
        return self.dt_base * self.superstep


@dataclass(frozen=True)
class RunPlan:
    """What the recording scan specializes on besides the network: its length and outputs."""

    n_supersteps: int
    n_samples: tuple[tuple[int, ...], ...]  # per subnetwork, per monitor


@dataclass(frozen=True)
class Plan:
    """A plan completed with a run length and a warm-up length.

    Warm-up and recording are separate scans, compiled separately, so that changing the
    warm-up alone does not recompile the recording (design.md §4.7).
    """

    network: NetworkPlan
    run: RunPlan
    n_warmup: int  # supersteps


@jax.tree_util.register_dataclass
@dataclass(frozen=True)
class SubnetParams:
    theta: dict[str, Array]  # parameter name -> (n_nodes,)


@jax.tree_util.register_dataclass
@dataclass(frozen=True)
class Params:
    subnets: dict[str, SubnetParams]  # by subnetwork name
