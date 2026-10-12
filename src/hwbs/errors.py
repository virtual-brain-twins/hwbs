"""Typed errors and warnings. Messages quote user-facing names, never internal indices."""


class ConfigurationError(ValueError):
    """The network specification is invalid or inconsistent."""


class PortError(ConfigurationError):
    """A port or state-variable name does not resolve against the model."""


class RateError(ConfigurationError):
    """Time steps or time spans are not commensurate with the time grid."""


class ParameterRangeWarning(UserWarning):
    """A parameter value lies outside the range its model declares as meaningful."""


class PaddingWarning(UserWarning):
    """A sparse connection's fan-in layout holds many more slots than edges (design.md §4.8)."""
