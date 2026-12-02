"""The compiled plan (static) and parameters (dynamic).

`Plan` and everything in it is a static argument to the jitted runtime: frozen, hashable, and
holding no arrays. What sorts a quantity into it is what `jit` must specialize on. `Params` is
a pytree, so the runtime can be differentiated and vmapped with respect to it without
recompiling.
"""

from dataclasses import dataclass
from fractions import Fraction
from functools import cached_property
from typing import TYPE_CHECKING, Literal

import jax
import numpy as np

from hwbs.connectivity.coupling import Coupling
from hwbs.connectivity.select import PortSelection
from hwbs.integrate import Stepper
from hwbs.models.base import DiscreteModel
from hwbs.monitors.base import Transform
from hwbs.ports import PostFn
from hwbs.stimuli.series import SeriesRead
from hwbs.typing import Array

if TYPE_CHECKING:
    from hwbs.network.compile import NodeBatched, StimulusBatched


@dataclass(frozen=True)
class StaticArray:
    """A NumPy array held in the static plan: hashed and compared by its bytes, so a change to
    it recompiles."""

    data: bytes
    shape: tuple[int, ...]
    dtype: str

    @classmethod
    def of(cls, array: np.ndarray) -> "StaticArray":
        array = np.ascontiguousarray(array)
        return cls(array.tobytes(), array.shape, array.dtype.str)

    @cached_property
    def array(self) -> np.ndarray:
        return np.frombuffer(self.data, dtype=self.dtype).reshape(self.shape)


@dataclass(frozen=True)
class MonitorPlan:
    selection: PortSelection
    dt: Fraction  # emit interval, ms
    n_dt: int  # steps of the subnetwork per emitted sample
    n_window: int  # steps averaged into each sample
    n_ahead: int  # lookahead T+_mon, in steps
    step: Fraction  # the subnetwork's dt, ms
    transform: Transform | None = None  # the stateful stage ahead of the average (Bold)

    @property
    def ahead(self) -> Fraction:
        """The lookahead in ms: a sample is labelled this much before the step completing it."""
        return self.n_ahead * self.step

    @property
    def accumulates(self) -> bool:
        """Windows tile the run exactly and look nowhere else, so no ring is needed."""
        return self.n_window == self.n_dt and self.n_ahead == 0


@dataclass(frozen=True)
class ConnectionPlan:
    label: str  # for messages
    source: str  # subnetwork names
    target: str
    selection: PortSelection  # pi_src
    port: int  # the target input port
    reference: PortSelection | None  # pi_tgt, iff the coupling needs_target
    coupling: Coupling
    bridge: str
    # Which of the delay leaves `ConnectionParams` carries; 'none' reads the newest sample, and
    # 'static' the delays held in `static_delays` instead.
    delays: Literal["none", "delays", "lengths", "static"]
    # tau in base ticks, fixed at configure time: the `ceil` and `nearest` bridges only. In the
    # layout of the weights, so `(n_tgt, K)` for a sparse connection.
    static_delays: StaticArray | None
    # The derived buffer of the source it reads, an index into its `SubnetPlan.derived`.
    buffer: int
    # K, the fan-in width, for a sparse W^c: the layout is `(n_tgt, K)` and the source nodes are
    # `ConnectionParams.cols`. None for a dense one, `(n_tgt, n_src)` with the columns implicit.
    fan_in: int | None = None


@dataclass(frozen=True)
class DerivedPlan:
    """A signal derived from a subnetwork's history, the buffer connections read:
    one scalar per node, reduced by a `pi^c_src` once per source step rather than at
    every read, and for a `mean` bridge averaged over its window too -- sample `s` is
    `pi(mean of the history's samples s - n_w + 1 .. s)`. Connections that agree on both share
    it."""

    selection: PortSelection  # pi_src
    window: int  # n_w, in samples of the subnetwork; 1 reads single samples
    horizon: int  # entries, sized by the delays of the connections reading it


@dataclass(frozen=True)
class StimulusPlan:
    port: int  # the input port driven
    # The time course, vmapped over the nodes; None for a series, which `series` reads instead.
    course: "StimulusBatched | None"
    series: SeriesRead | None


@dataclass(frozen=True)
class SubnetPlan:
    name: str
    size: int
    dt: Fraction
    ticks: int  # m_S: base ticks per step of this subnetwork
    dynamics: "NodeBatched"
    stepper: Stepper
    monitors: tuple[MonitorPlan, ...]
    posts: tuple[PostFn | None, ...]  # h_post per input port; None is the identity
    incoming: tuple[int, ...]  # indices into NetworkPlan.connections of those targeting it
    horizon: int  # history entries; 0 when no connection reads this subnetwork
    derived: tuple[DerivedPlan, ...]  # buffers derived from the history, for the connections
    # What the subnetwork draws for, each a consumer of its PRNG key: state noise, input noise,
    # a probabilistic F. Static, so a deterministic network runs with no PRNG machinery at all.
    state_noise: bool
    input_noise: bool
    stochastic: bool  # the model's own F draws
    stimuli: tuple[StimulusPlan, ...] = ()

    @property
    def noisy(self) -> bool:
        """Whether the subnetwork draws at all, and so carries a key."""
        return self.state_noise or self.input_noise or self.stochastic

    @property
    def discrete(self) -> bool:
        return self.dynamics.discrete

    @property
    def n_state(self) -> int:
        return len(self.dynamics.model.state_vars)

    @property
    def n_inputs(self) -> int:
        return len(self.dynamics.model.input_ports)

    @property
    def n_outputs(self) -> int:
        return len(self.dynamics.model.output_ports)

    @property
    def n_eps(self) -> int:
        """The standard normals the model's own F takes per node and step; 0 if it draws none."""
        model = self.dynamics.model
        return model.n_eps if self.stochastic and isinstance(model, DiscreteModel) else 0


@dataclass(frozen=True)
class NetworkPlan:
    """The structural plan: everything `configure()` fixes without a run length."""

    dt_base: Fraction
    superstep: int  # L, in base ticks
    subnets: tuple[SubnetPlan, ...]  # in declaration order, which is the order of `Result`
    connections: tuple[ConnectionPlan, ...]
    # Supersteps whose noise is drawn at once; it changes speed, not results.
    noise_block: int = 1

    @property
    def superstep_ms(self) -> Fraction:
        return self.dt_base * self.superstep

    def subnet(self, name: str) -> SubnetPlan:
        return next(sp for sp in self.subnets if sp.name == name)


@dataclass(frozen=True)
class RunPlan:
    """What the recording scan specializes on besides the network: its length and outputs."""

    n_supersteps: int
    n_samples: tuple[tuple[int, ...], ...]  # per subnetwork, per monitor


@dataclass(frozen=True)
class Plan:
    """A plan completed with a run length and a warm-up length.

    Warm-up and recording are separate scans, compiled separately, so that changing the
    warm-up alone does not recompile the recording.
    """

    network: NetworkPlan
    run: RunPlan
    n_warmup: int  # supersteps


@jax.tree_util.register_dataclass
@dataclass(frozen=True)
class StimulusParams:
    weights: Array  # (n_nodes,)
    theta: dict[str, Array]  # the time course's parameters, name -> (n_nodes,)
    values: Array | None  # the samples of a series, (K,) or (K, n_nodes); None otherwise


@jax.tree_util.register_dataclass
@dataclass(frozen=True)
class SubnetParams:
    theta: dict[str, Array]  # parameter name -> (n_nodes,)
    # Diagonal of Sigma, [state] * ms^-1/2, (n_nodes, d_x); zero where no noise is set. None
    # without state noise.
    sigma: Array | None
    # sigma_in, per step in the units of each port, (n_nodes, d_I); zero where no noise is set.
    # None without input noise, which only a discrete-time model has.
    sigma_in: Array | None
    stimuli: tuple[StimulusParams, ...] = ()  # aligned with SubnetPlan.stimuli


@jax.tree_util.register_dataclass
@dataclass(frozen=True)
class ConnectionParams:
    """W^c and D^c. The delays are dynamic: everything derived from them is computed in the
    prologue, so sweeping them recompiles nothing."""

    weights: Array  # (n_tgt, n_src), or (n_tgt, K) for a sparse connection, zero in the padding
    delays: Array | None  # tau in base ticks, laid out as the weights; with delays=
    lengths: Array | None  # mm, laid out as the weights; with lengths=
    velocity: Array | None  # mm/ms, scalar; with lengths=
    # The source node of each slot, (n_tgt, K), for a sparse connection: the pattern is
    # dynamic, only its width is not. None for a dense one.
    cols: Array | None = None


@jax.tree_util.register_dataclass
@dataclass(frozen=True)
class Params:
    subnets: dict[str, SubnetParams]  # by subnetwork name
    connections: tuple[ConnectionParams, ...]  # aligned with NetworkPlan.connections
