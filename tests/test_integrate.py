"""Steppers in isolation, against the matrix exponential (design.md §6)."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from hwbs.integrate import STEPPERS, euler, heun
from hwbs.models import Linear
from reference import DAMPED_ROTATION, convergence_order, linear_solution

EXPECTED_ORDER = {"euler": 1, "heun": 2}


def _integrate(stepper, model, x0, dt, n_steps):
    theta = {"gamma": jnp.asarray(0.0)}
    u = jnp.zeros(model.n_input_ports)

    @jax.jit
    def run(x):
        def body(_, x):
            return stepper(model.dfun, x, theta, lambda s: u, dt, None)

        return jax.lax.fori_loop(0, n_steps, body, x)

    return np.asarray(run(jnp.asarray(x0)))


def test_registry():
    assert set(EXPECTED_ORDER) == set(STEPPERS)


@pytest.mark.x64
@pytest.mark.parametrize("method", sorted(EXPECTED_ORDER))
def test_convergence_order(method):
    model = Linear(DAMPED_ROTATION)
    x0 = np.array([1.0, 0.0])
    T = 4.0
    exact = linear_solution(DAMPED_ROTATION, 0.0, x0, np.array([T]))[0]

    dts = np.array([0.04, 0.02, 0.01, 0.005])
    errors = np.array(
        [
            np.linalg.norm(_integrate(STEPPERS[method], model, x0, dt, round(T / dt)) - exact)
            for dt in dts
        ]
    )
    assert convergence_order(dts, errors) == pytest.approx(EXPECTED_ORDER[method], abs=0.1)


@pytest.mark.parametrize("stepper", [euler, heun])
def test_shape_agnostic(stepper):
    """The same stepper serves one node and a batch of them."""
    dfun = lambda x, theta, u: -x + u  # noqa: E731
    x = jnp.ones((5, 3))
    u = jnp.zeros((5, 3))
    out = stepper(dfun, x, {}, lambda s: u, 0.1, None)
    assert out.shape == (5, 3)


def test_heun_stage_times():
    """Heun reads its input at both ends of the step: at 0 and at dt, in ms."""
    seen: list[float] = []

    def u_of(s):
        seen.append(s)
        return jnp.zeros(1)

    heun(lambda x, theta, u: -x, jnp.ones(1), {}, u_of, 0.25, None)
    assert seen == [0.0, 0.25]
