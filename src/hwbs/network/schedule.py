"""The multi-rate schedule: base tick, steps in base ticks, the superstep (design.md §5).

Everything here is exact integer or `Fraction` arithmetic on the host. Which subnetwork fires on
which tick of the superstep is a compile-time constant, so the scan body is straight-line code.

The base tick is the *smallest* dt, not the gcd. A gcd rule would accept 0.3 alongside 0.7 and
invent a tick on which nothing fires. Requiring multiples of the fastest step keeps the fastest
subnetwork firing on every tick, and makes commensurability a check the user can fail.

The superstep, `lcm` of the steps in base ticks, is unrolled into the body. That costs compile
time, not run time. Mutually prime ratios make it explode, so past `MAX_SUPERSTEP` they are
rejected. The alternative would be a rolled loop, one tick per iteration with `lax.switch` on the
phase. It would be a second implementation of the loop, and under a `vmap` over the state its
switch would degenerate into evaluating every branch.
"""

import itertools
from collections.abc import Sequence
from dataclasses import dataclass
from fractions import Fraction

from hwbs import timegrid
from hwbs.errors import RateError
from hwbs.timegrid import format_ms

# The longest superstep, in base ticks, that is unrolled into the scan body. Every rate
# combination anyone actually wants fits; mutually prime ratios that do not are rejected rather
# than given a second, rolled implementation of the loop.
MAX_SUPERSTEP = 1024


@dataclass(frozen=True)
class Schedule:
    dt_base: Fraction  # the smallest dt, ms
    ticks: dict[str, int]  # m_S, base ticks per step, by subnetwork name
    superstep: int  # L = lcm(m_S), in base ticks


def build(steps: Sequence[tuple[str, Fraction]]) -> Schedule:
    """The schedule of subnetworks given as `(name, dt)`.

    Every dt must be an integer multiple of the smallest, and the superstep within
    `MAX_SUPERSTEP`.
    """
    dt_base = timegrid.base_tick(dt for _, dt in steps)
    ticks = {
        name: timegrid.as_multiple(
            dt, dt_base, f"dt of subnetwork '{name}'", "the smallest dt in the network"
        )
        for name, dt in steps
    }
    superstep = timegrid.lcm(ticks.values())
    if superstep > MAX_SUPERSTEP:
        # Name the pair that blows it up most: neither a multiple of the other, largest lcm.
        pairs = [
            (a, b)
            for a, b in itertools.combinations(steps, 2)
            if ticks[a[0]] % ticks[b[0]] and ticks[b[0]] % ticks[a[0]]
        ]
        a, b = max(pairs, key=lambda p: timegrid.lcm((ticks[p[0][0]], ticks[p[1][0]])))
        raise RateError(
            f"the superstep, the least common multiple of the subnetwork dt, is {superstep} "
            f"base ticks of {format_ms(dt_base)}, beyond the limit of {MAX_SUPERSTEP}: "
            f"dt of subnetwork '{a[0]}' = {format_ms(a[1])} and of '{b[0]}' = {format_ms(b[1])} "
            "are far from commensurate; make one a multiple of the other"
        )
    return Schedule(dt_base, ticks, superstep)


def firing_ticks(step_ticks: int, superstep: int) -> range:
    """The ticks of the superstep on which a subnetwork stepping every `step_ticks` fires."""
    return range(0, superstep, step_ticks)


def read_phases(target_ticks: int, source_ticks: int, superstep: int) -> tuple[int, ...]:
    """The phases `r = n mod m_src` at which a target reads a source: the only way where a
    read lands on the source's grid depends on the tick."""
    return tuple(sorted({p % source_ticks for p in firing_ticks(target_ticks, superstep)}))
