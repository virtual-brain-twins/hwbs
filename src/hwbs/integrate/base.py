"""The stepper protocol: turning f into one step of size dt."""

from typing import Protocol

from hwbs.typing import Array, DFun, InputOf, Key, Theta


class Stepper(Protocol):
    """Advance `x` by one step of `dt` ms under `dfun`.

    Shape-agnostic: the same stepper serves one node or a vmapped subnetwork. The input is a
    callable of stage time (ms from the start of the step) rather than an array, so that a
    per-stage evaluation of delayed inputs can be added later without changing this interface
    (design.md §5); v1 returns the same `u` for every stage. `key` is `None` for a
    deterministic stepper.
    """

    def __call__(
        self, dfun: DFun, x: Array, theta: Theta, u_of: InputOf, dt: float, key: Key | None
    ) -> Array: ...
