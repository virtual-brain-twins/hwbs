"""Session-wide test configuration.

x64 is enabled for the whole suite: at float32 the convergence measurements of
docs/design.md §6 report the floating-point floor rather than the order of the method under
test. It is switched here and only here — `hwbs` itself never touches the global JAX config,
and the float32 CI job (HWBS_TEST_X64=0, `-m "not x64"`) exists to keep it that way.
"""

import os

import jax
import numpy as np
import pytest

jax.config.update("jax_enable_x64", os.environ.get("HWBS_TEST_X64", "1") != "0")


@pytest.fixture
def rng():
    """Seeded NumPy generator, for host-side reference computations."""
    return np.random.default_rng(20260907)


@pytest.fixture
def key():
    """Seeded JAX key, for anything that draws inside a simulation."""
    return jax.random.key(0)


@pytest.fixture
def rtol():
    """Round-off tolerance for a handful of floating-point operations at the active precision.

    For checks that must hold up to round-off and nothing more -- not for accuracy
    measurements, which carry their own tolerances.
    """
    return 1e-12 if jax.config.read("jax_enable_x64") else 1e-5
