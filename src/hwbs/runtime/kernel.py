"""One subnetwork step (design.md §5, steps 1-5)."""

from collections.abc import Mapping

import jax.numpy as jnp

from hwbs.network.plan import SubnetPlan
from hwbs.typing import Array


def step_subnetwork(sp: SubnetPlan, theta: Mapping[str, Array], x: Array) -> tuple[Array, Array]:
    """x_k -> (x_{k+1}, y_{k+1}) for every node of one subnetwork."""
    # With no connections every port is unconnected, and an unconnected port keeps the
    # identity h_post (design.md §4.2), so the input is exactly zero.
    u = jnp.zeros((sp.size, sp.n_inputs), dtype=x.dtype)
    x_next = sp.stepper(sp.dynamics.dfun, x, theta, lambda s: u, float(sp.dt), None)
    return x_next, sp.dynamics.observe(x_next, theta)
