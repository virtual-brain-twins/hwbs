"""hwbs — whole-brain simulations with heterogeneous models."""

from hwbs import models, monitors, stimuli
from hwbs.connectivity import coupling
from hwbs.errors import ConfigurationError, ParameterRangeWarning, PortError, RateError
from hwbs.models import ContinuousModel, DiscreteModel, ParamSpec
from hwbs.network import Network, Subnetwork
from hwbs.result import Result, Series

__all__ = [
    "ConfigurationError",
    "ContinuousModel",
    "DiscreteModel",
    "Network",
    "ParamSpec",
    "ParameterRangeWarning",
    "PortError",
    "RateError",
    "Result",
    "Series",
    "Subnetwork",
    "coupling",
    "models",
    "monitors",
    "stimuli",
]
