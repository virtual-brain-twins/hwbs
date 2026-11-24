"""Model protocols and the model library."""

from hwbs.models.ann import RSSM, DeterministicRNN
from hwbs.models.base import ContinuousModel, DiscreteModel, ParamSpec
from hwbs.models.library import (
    JansenRit,
    Linear,
    MontbrioPazoRoxin,
    ReducedWongWang,
    WilsonCowan,
)

__all__ = [
    "RSSM",
    "ContinuousModel",
    "DeterministicRNN",
    "DiscreteModel",
    "JansenRit",
    "Linear",
    "MontbrioPazoRoxin",
    "ParamSpec",
    "ReducedWongWang",
    "WilsonCowan",
]
