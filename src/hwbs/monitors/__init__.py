"""Monitors: what is recorded from each subnetwork, and at what rate."""

from hwbs.monitors.base import Monitor
from hwbs.monitors.bold import Bold
from hwbs.monitors.temporal import Raw, Subsample, TemporalAverage

__all__ = ["Bold", "Monitor", "Raw", "Subsample", "TemporalAverage"]
