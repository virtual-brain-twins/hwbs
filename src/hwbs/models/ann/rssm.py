"""A recurrent state-space model (docs/trained_model_format.md §5.5), run on its prior: there are
no observations to condition on during a simulation.

The state is `x = [h, s]`, or `[h, c, s]` for an LSTM cell: a deterministic recurrent part `h`
(and the LSTM's cell state `c`) and a Gaussian latent `s`, named `h0, ...`, `c0, ...`, `s0, ...`
as state variables. One step is

    h', [c'] = cell([s, I~, theta~], h, [c])
    mean, logvar = split(MLP_prior(h'))
    s' = mean + exp(logvar / 2) eps                 eps the step's d_s standard normals

and the observation function is `y = T(mu + sd o)`, with `o` the first half of
`MLP_decoder([h, s])`. The normals `eps` are drawn by the loop with the rest of the noise
(design.md §4.5); `sample=False` declares the model deterministic, so it is given none and `s'`
is the prior mean.
"""

from collections.abc import Mapping, Sequence
from os import PathLike
from typing import Any, Self

import jax.numpy as jnp

from hwbs.models.ann import format
from hwbs.models.ann.cells import GRU, LSTM, Cell
from hwbs.models.ann.layers import MLP
from hwbs.models.ann.trained import ColumnLike, Scaling, TrainedModel
from hwbs.typing import Array, Theta, Time


class RSSM(TrainedModel):
    """A trained `rssm`, read with `RSSM.from_file(path)` or built from its parts.

    Args:
        dt: The time step in ms, intrinsic to the model.
        inputs: The input ports, as `Column`s or bare names.
        parameters: The entries of theta, as `Column`s or bare names.
        observables: The output ports, as `Column`s or bare names.
        cell: A `cells.GRU` or `cells.LSTM` over `h`, taking `d_s + d_I + d_theta` inputs.
        prior: The `MLP` from `h` to the mean and log-variance of `s`, `2 d_s` outputs.
        decoder: The `MLP` from `[h, s]` to the observables and their log-variance, `2 d_y`
            outputs.
        input_scaling: A `Scaling`; None is the identity.
        parameter_scaling: A `Scaling`; None is the identity.
        observable_scaling: A `Scaling`; None is the identity.
        observable_transform: `"identity"` or `"exp"` per observable; None is identity
            throughout.
        sample: False runs the prior on its mean, which makes the model deterministic.
    """

    MODEL = "rssm"

    def __init__(
        self,
        *,
        dt: Time,
        inputs: Sequence[ColumnLike],
        parameters: Sequence[ColumnLike],
        observables: Sequence[ColumnLike],
        cell: Cell,
        prior: MLP,
        decoder: MLP,
        input_scaling: Scaling | None = None,
        parameter_scaling: Scaling | None = None,
        observable_scaling: Scaling | None = None,
        observable_transform: Sequence[str] | None = None,
        sample: bool = True,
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
        if not isinstance(cell, GRU | LSTM):
            raise self._error(f"the cell is a {type(cell).__name__}; expected a GRU or LSTM")
        d_h = cell.d_x
        if prior.n_in != d_h:
            raise self._error(f"the prior takes {prior.n_in} inputs; expected d_h = {d_h}")
        if prior.n_out % 2:
            raise self._error(
                f"the prior gives {prior.n_out} outputs; expected an even number, 2 d_s: the "
                "mean and the log-variance of s"
            )
        d_s = prior.n_out // 2
        d_v = d_s + len(self.inputs) + len(self.parameters)
        if cell.d_v != d_v:
            raise self._error(
                f"the cell takes {cell.d_v} inputs; expected d_s + d_I + d_θ = {d_v}, the latent, "
                "the inputs and the parameters"
            )
        if decoder.n_in != d_h + d_s:
            raise self._error(
                f"the decoder takes {decoder.n_in} inputs; expected d_h + d_s = {d_h + d_s}"
            )
        d_y = len(self.observables)
        if decoder.n_out != 2 * d_y:
            raise self._error(
                f"the decoder gives {decoder.n_out} outputs; expected 2 d_y = {2 * d_y}, the "
                "observables and their log-variance"
            )
        self.cell, self.prior, self.decoder = cell, prior, decoder
        self.d_h, self.d_s = d_h, d_s
        self.stochastic = bool(sample)
        self.n_eps = d_s
        self._lstm = isinstance(cell, LSTM)
        names = [f"h{k}" for k in range(d_h)]
        if self._lstm:
            names += [f"c{k}" for k in range(d_h)]
        self._set_state([*names, *(f"s{k}" for k in range(d_s))])

    @classmethod
    def from_file(cls, path: str | PathLike[str], *, sample: bool = True) -> Self:
        """Read the model in the file at `path`, which must hold an `rssm`."""
        meta, arrays = format.read(path)
        return cls._from_contents(meta, arrays, f"model file '{path}'", sample=sample)

    @classmethod
    def _from_contents(
        cls, meta: object, arrays: Mapping[str, Any], where: str, *, sample: bool = True
    ) -> Self:
        contents = format.parse(meta, arrays, where)
        format.check_model(contents, cls.MODEL)
        arch, a = contents.architecture, contents.arrays
        with format.located(where):
            model = cls(
                dt=contents.dt,
                inputs=contents.inputs,
                parameters=contents.parameters,
                observables=contents.observables,
                cell=format.read_cell(a, arch["cell"], arch["activation"]),
                prior=format.read_mlp(a, "prior", arch["activation"]),
                decoder=format.read_mlp(a, "decoder", arch["activation"]),
                observable_transform=arch["observable_transform"],
                sample=sample,
                **format.read_scalings(a),
            )
            format.finish(model, contents, model.d_s)
        return model

    def step(self, x: Array, theta: Theta, u: Array, eps: Array | None) -> Array:
        d_h = self.d_h
        h, s = x[:d_h], x[x.shape[0] - self.d_s :]
        c = x[d_h : 2 * d_h] if self._lstm else None
        v = jnp.concatenate([s, self._cell_input(u, theta, x)])
        h_next, c_next = self.cell(v, h, c)
        mean, logvar = jnp.split(self.prior(h_next), 2)
        s_next = mean if eps is None else mean + jnp.exp(logvar / 2) * eps
        parts = [h_next, s_next] if c_next is None else [h_next, c_next, s_next]
        return jnp.concatenate(parts)

    def observe(self, x: Array, theta: Theta) -> Array:
        hs = jnp.concatenate([x[: self.d_h], x[x.shape[0] - self.d_s :]])
        return self._output(self.decoder(hs)[: self.n_output_ports])
