"""The prologue: Params -> gather offsets and bridge weights, once per call, ahead of the loop
(design.md §4.4).

Everything derived from a delay is computed here, from traced `Params`, so the delays stay
dynamic and the scan body does nothing with them but integer gathers.
"""

from collections.abc import Mapping

import jax.numpy as jnp
import numpy as np

from hwbs.connectivity import bridge, delays
from hwbs.connectivity.bridge import Read
from hwbs.network.plan import ConnectionParams, ConnectionPlan, NetworkPlan, Params
from hwbs.network.schedule import read_phases
from hwbs.typing import Array

# Per connection, where each (target, source) pair reads, keyed by the reader's phase
# r = tick mod m_src -- the only way the read depends on the tick.
type Offsets = tuple[Mapping[int, Read[Array]], ...]


def offsets(plan: NetworkPlan, params: Params) -> Offsets:
    result = []
    for cp, cparams in zip(plan.connections, params.connections, strict=True):
        m_src = plan.subnet(cp.source).ticks
        m_tgt = plan.subnet(cp.target).ticks
        phases = read_phases(m_tgt, m_src, plan.superstep)
        if cp.static_delays is not None:
            # Fixed delays: the read is worked out on the host, and enters as a constant.
            reads = {
                r: _constant(bridge.read(cp.bridge, cp.static_delays.array, m_src, r))
                for r in phases
            }
        else:
            ticks = delay_ticks(plan, cp, cparams)
            reads = {r: bridge.read(cp.bridge, ticks, m_src, r) for r in phases}
        result.append(reads)
    return tuple(result)


def _constant(read: Read[np.ndarray]) -> Read[Array]:
    upper = None if read.upper is None else jnp.asarray(read.upper)
    weight = None if read.weight is None else jnp.asarray(read.weight)
    return Read(jnp.asarray(read.offsets), upper, weight)


def delay_ticks(plan: NetworkPlan, cp: ConnectionPlan, cparams: ConnectionParams) -> Array:
    """tau^c in base ticks: `(n_tgt, n_src)`, or a scalar zero for a connection without delays.

    With lengths, `D = L / v` is formed here, so the velocity is a single traced scalar.
    """
    match cp.delays:
        case "none":
            return jnp.zeros((), dtype=cparams.weights.dtype)
        case "delays":
            assert cparams.delays is not None
            return cparams.delays
        case "static":
            raise AssertionError(f"{cp.label}: static delays are read from the plan")
        case "lengths":
            assert cparams.lengths is not None and cparams.velocity is not None
            per_ms = plan.dt_base.denominator / plan.dt_base.numerator
            return delays.snap(cparams.lengths / cparams.velocity * per_ms)
