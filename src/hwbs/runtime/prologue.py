"""The prologue: Params -> gather offsets, once per call, ahead of the loop (design.md §4.4).

Everything derived from a delay is computed here, from traced `Params`, so the delays stay
dynamic and the scan body does nothing with them but integer gathers.
"""

from collections.abc import Mapping

import jax.numpy as jnp

from hwbs.connectivity import bridge, delays
from hwbs.network.plan import ConnectionParams, ConnectionPlan, NetworkPlan, Params
from hwbs.typing import Array

# Per connection, the offsets each (target, source) pair reads at, keyed by the reader's phase
# r = tick mod m_src -- the only way the offsets depend on the tick.
type Offsets = tuple[Mapping[int, Array], ...]


def offsets(plan: NetworkPlan, params: Params) -> Offsets:
    result = []
    for cp, cparams in zip(plan.connections, params.connections, strict=True):
        m_src = plan.subnet(cp.source).ticks
        m_tgt = plan.subnet(cp.target).ticks
        ticks = delay_ticks(plan, cp, cparams)
        phases = sorted({p % m_src for p in range(0, plan.superstep, m_tgt)})
        result.append({r: bridge.floor_offsets(ticks, m_src, r) for r in phases})
    return tuple(result)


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
        case "lengths":
            assert cparams.lengths is not None and cparams.velocity is not None
            per_ms = plan.dt_base.denominator / plan.dt_base.numerator
            return delays.snap(cparams.lengths / cparams.velocity * per_ms)
