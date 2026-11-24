"""Models built from trained artificial neural networks (docs/reference/trained-model-format.md).

A model is read from a file with `load(path)`, or `DeterministicRNN.from_file` and
`RSSM.from_file`; or built from its parts: `Column`s for its interface, `Scaling`s, `MLP`s and a
cell from `cells`.
"""

from os import PathLike

from hwbs.errors import ConfigurationError
from hwbs.models.ann import cells, format
from hwbs.models.ann.deterministic_rnn import DeterministicRNN
from hwbs.models.ann.layers import MLP
from hwbs.models.ann.rssm import RSSM
from hwbs.models.ann.trained import Column, Scaling, TrainedModel

MODEL_TYPES: dict[str, type[DeterministicRNN] | type[RSSM]] = {
    DeterministicRNN.MODEL: DeterministicRNN,
    RSSM.MODEL: RSSM,
}


def load(path: str | PathLike[str]) -> TrainedModel:
    """The model in the trained-model file at `path`, of the class its `model` names."""
    where = f"model file '{path}'"
    meta, arrays = format.read(path)
    model = meta.get("model") if isinstance(meta, dict) else None
    if model not in MODEL_TYPES:
        # Let the full check report it: a wrong format or version comes before the model type.
        format.parse(meta, arrays, where)
        raise ConfigurationError(f"{where}: unknown meta.model {model!r}")
    return MODEL_TYPES[model]._from_contents(meta, arrays, where)


__all__ = [
    "MLP",
    "RSSM",
    "Column",
    "DeterministicRNN",
    "Scaling",
    "TrainedModel",
    "cells",
    "load",
]
