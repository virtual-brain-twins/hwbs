"""Monitors: what is recorded from each subnetwork, and at what rate."""

from hwbs.monitors.base import Monitor
from hwbs.monitors.temporal import Raw

__all__ = ["Monitor", "Raw"]
