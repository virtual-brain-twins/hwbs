"""A deterministic recurrent network (docs/trained_model_format.md §5.4): the cell updates the
whole state, with the scaled inputs and parameters as its input,

    x' = cell([I~, theta~], x),        y = T(mu + sd o),   o = x[:d_y] or MLP(x[readout]).

The state variables are `x0, ..., x{d_x-1}`.
"""

from collections.abc import Mapping, Sequence
from os import PathLike
from typing import Any, Self

import jax.numpy as jnp
import numpy as np

from hwbs.models.ann import format
from hwbs.models.ann.cells import GRU, LPV, Cell, ResidualMLP
from hwbs.models.ann.layers import MLP
from hwbs.models.ann.trained import ColumnLike, Scaling, TrainedModel
from hwbs.typing import Array, Theta, Time


class DeterministicRNN(TrainedModel):
    """A trained `deterministic_rnn`, read with `DeterministicRNN.from_file(path)` or built from
    its parts.

    Args:
        dt: The time step in ms, intrinsic to the model.
        inputs: The input ports, as `Column`s or bare names.
        parameters: The entries of theta, as `Column`s or bare names.
        observables: The output ports, as `Column`s or bare names.
        cell: A `cells.ResidualMLP`, `cells.LPV` or `cells.GRU`, taking `d_I + d_theta`
            inputs.
        observation: The `MLP` that reads the observables off the state variables
            `readout`; None reads the first `d_y` state variables.
        readout: The state variables `observation` reads, by index; all of them, in order,
            by default.
        input_scaling: A `Scaling`; None is the identity.
        parameter_scaling: A `Scaling`; None is the identity.
        observable_scaling: A `Scaling`; None is the identity.
        observable_transform: `"identity"` or `"exp"` per observable; None is identity
            throughout.
    """

    MODEL = "deterministic_rnn"
    stochastic = False
    n_eps = 0

    def __init__(
        self,
        *,
        dt: Time,
        inputs: Sequence[ColumnLike],
        parameters: Sequence[ColumnLike],
        observables: Sequence[ColumnLike],
        cell: Cell,
        observation: MLP | None = None,
        readout: Sequence[int] | None = None,
        input_scaling: Scaling | None = None,
        parameter_scaling: Scaling | None = None,
        observable_scaling: Scaling | None = None,
        observable_transform: Sequence[str] | None = None,
    ) -> None:
        super().__init__(
            dt=dt,
            inputs=inputs,
            parameters=parameters,
            observables=observables,
            input_scaling=input_scaling,
            parameter_scaling=parameter_scaling,
            observable_scaling=observable_scaling,
            observable_transform=observable_transform,
        )
        if not isinstance(cell, ResidualMLP | LPV | GRU):
            raise self._error(
                f"the cell is a {type(cell).__name__}; expected a ResidualMLP, LPV or GRU"
            )
        d_v = len(self.inputs) + len(self.parameters)
        if cell.d_v != d_v:
            raise self._error(
                f"the cell takes {cell.d_v} inputs; expected d_I + d_θ = {d_v}, the inputs and "
                "the parameters"
            )
        d_x, d_y = cell.d_x, len(self.observables)
        self.cell = cell

        self.observation = observation
        self.readout: tuple[int, ...] | None = None
        if observation is None:
            if readout is not None:
                raise self._error("a readout is given, but no observation MLP to read it")
            if d_y > d_x:
                raise self._error(
                    f"without an observation MLP, the observables are the first d_y = {d_y} "
                    f"state variables, but the state has d_x = {d_x}"
                )
        else:
            indices = list(range(d_x)) if readout is None else list(readout)
            if not indices or not all(
                isinstance(i, int | np.integer) and not isinstance(i, bool) for i in indices
            ):
                raise self._error("the readout must be a non-empty list of state indices")
            if len(set(indices)) != len(indices):
                raise self._error(f"the readout repeats an index: {indices}")
            if not all(0 <= i < d_x for i in indices):
                raise self._error(
                    f"the readout {indices} has an index outside the state, [0, {d_x})"
                )
            if observation.n_in != len(indices):
                raise self._error(
                    f"the observation MLP takes {observation.n_in} inputs; expected one per "
                    f"readout index, {len(indices)}"
                )
            if observation.n_out != d_y:
                raise self._error(
                    f"the observation MLP gives {observation.n_out} outputs; expected one per "
                    f"observable, {d_y}"
                )
            self.readout = tuple(int(i) for i in indices)
        self._set_state([f"x{k}" for k in range(d_x)])

    @classmethod
    def from_file(cls, path: str | PathLike[str]) -> Self:
        """Read the model in the file at `path`, which must hold a `deterministic_rnn`."""
        meta, arrays = format.read(path)
        return cls._from_contents(meta, arrays, f"model file '{path}'")

    @classmethod
    def _from_contents(cls, meta: object, arrays: Mapping[str, Any], where: str) -> Self:
        contents = format.parse(meta, arrays, where)
        format.check_model(contents, cls.MODEL)
        arch, a = contents.architecture, contents.arrays
        observation = arch["observation"]
        with format.located(where):
            model = cls(
                dt=contents.dt,
                inputs=contents.inputs,
                parameters=contents.parameters,
                observables=contents.observables,
                cell=format.read_cell(a, arch["cell"], arch["activation"]),
                observation=None
                if observation["type"] == "identity"
                else format.read_mlp(a, "observation", arch["activation"]),
                readout=observation.get("readout"),
                observable_transform=arch["observable_transform"],
                **format.read_scalings(a),
            )
            format.finish(model, contents, None)
        return model

    def step(self, x: Array, theta: Theta, u: Array, eps: Array | None) -> Array:
        return self.cell(self._cell_input(u, theta, x), x)[0]

    def observe(self, x: Array, theta: Theta) -> Array:
        if self.observation is None:
            o = x[: self.n_output_ports]
        else:
            assert self.readout is not None
            o = self.observation(x[jnp.asarray(self.readout)])
        return self._output(o)
