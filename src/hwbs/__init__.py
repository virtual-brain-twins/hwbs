"""hwbs — whole-brain simulations with heterogeneous models."""

from importlib.metadata import version as _version

from hwbs import coupling, models, monitors, stimuli
from hwbs.errors import (
    ConfigurationError,
    PaddingWarning,
    ParameterRangeWarning,
    PortError,
    RateError,
)
from hwbs.models import ContinuousModel, DiscreteModel, ParamSpec
from hwbs.network import Network, Subnetwork
from hwbs.result import Result, Series

# The installed package's version, from its metadata; pyproject.toml is the one place it is set.
__version__: str = _version("hwbs")

__all__ = [
    "ConfigurationError",
    "ContinuousModel",
    "DiscreteModel",
    "Network",
    "PaddingWarning",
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
