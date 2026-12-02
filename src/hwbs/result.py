"""Simulation results: ragged across monitors, so a structure rather than one array.

Both are pytrees, so a `Result` can be returned from a function under `vmap` or `jit`: the data
and the final state are its leaves, while the time labels -- which a parameter never changes --
are static, and are not batched.
"""

from collections.abc import Mapping
from dataclasses import dataclass

import jax
import numpy as np

from hwbs.network.plan import StaticArray
from hwbs.runtime.state import SimState
from hwbs.typing import Array


@dataclass(frozen=True)
class Series:
    """One monitor's output.

    Attributes:
        time: `(n_samples,)`, the sample labels in ms on the simulation clock: 0 at the start
            of the recording of the run begun from `init=`, and continued by a run continued
            from its `final_state`.
        data: `(n_samples, n_nodes, n_channels)`.
    """

    time: np.ndarray
    data: Array


jax.tree_util.register_pytree_node(
    Series,
    lambda s: ((s.data,), StaticArray.of(s.time)),
    lambda time, children: Series(time=time.array, data=children[0]),
)


class Result:
    """Monitor outputs by subnetwork (by name or position), then by monitor index:
    `result['cortex'][0].data`.

    A pytree, so it can be returned from a function under `jit`, `vmap` or `grad`.
    """

    def __init__(self, series: Mapping[str, tuple[Series, ...]], final_state: SimState) -> None:
        self._series = dict(series)
        self._names = tuple(series)
        self.final_state = final_state
        """The state at the end of the run; pass it back as `simulate(state=...)`."""

    @property
    def names(self) -> tuple[str, ...]:
        """Subnetwork names, in the order the network was declared with."""
        return self._names

    def __getitem__(self, key: str | int) -> tuple[Series, ...]:
        if isinstance(key, str):
            if key not in self._series:
                raise KeyError(f"no subnetwork '{key}'; the result holds {list(self._names)}")
            return self._series[key]
        return self._series[self._names[key]]

    def __len__(self) -> int:
        return len(self._names)

    def __repr__(self) -> str:
        counts = ", ".join(f"'{n}': {len(self._series[n])} monitor(s)" for n in self._names)
        return f"Result({counts})"


jax.tree_util.register_pytree_node(
    Result,
    lambda r: ((tuple(r[n] for n in r.names), r.final_state), r.names),
    lambda names, children: Result(dict(zip(names, children[0], strict=True)), children[1]),
)
