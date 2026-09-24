"""Simulation results: ragged across monitors, so a structure rather than one array."""

from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np

from hwbs.runtime.state import SimState
from hwbs.typing import Array


@dataclass(frozen=True)
class Series:
    """One monitor's output."""

    time: np.ndarray  # (n_samples,), ms, relative to the start of the run
    data: Array  # (n_samples, n_nodes, n_channels)


class Result:
    """Monitor outputs by subnetwork (by name or position), then by monitor index."""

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
