"""The stepper protocol: turning f into one step of size dt."""

from typing import Protocol

from hwbs.typing import Array, DFun, InputOf, Theta


class Stepper(Protocol):
    """Advance `x` by one step of `dt` ms under `dfun`.

    Shape-agnostic: the same stepper serves one node or a vmapped subnetwork. The input is a
    callable of stage time (ms from the start of the step) rather than an array, so that a
    per-stage evaluation of delayed inputs can be added later without changing this interface
    (design.md §5); v1 returns the same `u` for every stage.

    `sigma` is the diagonal of the state-noise diffusion coefficient, broadcasting against `x`,
    and `eta` the step's standard normals, one per entry of `x`; both are `None` without state
    noise. The caller draws `eta`, a block of steps at a time (design.md §4.5), but the noise
    increment is made here, because its sqrt(dt) scaling, and which stages share it, are part of
    the scheme. A deterministic stepper is never given noise.
    """

    def __call__(
        self,
        dfun: DFun,
        x: Array,
        theta: Theta,
        u_of: InputOf,
        dt: float,
        sigma: Array | None,
        eta: Array | None,
    ) -> Array: ...
