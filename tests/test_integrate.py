"""Steppers in isolation, against the matrix exponential (design.md §6)."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from hwbs.integrate import STEPPERS, STOCHASTIC, euler, euler_maruyama, heun, heun_stochastic, rk4
from hwbs.models import Linear
from reference import DAMPED_ROTATION, convergence_order, linear_solution

# Without noise a stochastic method is its deterministic counterpart, so it has the same order.
EXPECTED_ORDER = {"euler": 1, "heun": 2, "rk4": 4, "euler_maruyama": 1, "heun_stochastic": 2}


def _integrate(stepper, model, x0, dt, n_steps):
    theta = {"gamma": jnp.asarray(0.0)}
    u = jnp.zeros(model.n_input_ports)

    @jax.jit
    def run(x):
        def body(_, x):
            return stepper(model.dfun, x, theta, lambda s: u, dt, None, None)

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


@pytest.mark.parametrize("stepper", [euler, heun, rk4, euler_maruyama, heun_stochastic])
def test_shape_agnostic(stepper):
    """The same stepper serves one node and a batch of them."""
    dfun = lambda x, theta, u: -x + u  # noqa: E731
    x = jnp.ones((5, 3))
    u = jnp.zeros((5, 3))
    out = stepper(dfun, x, {}, lambda s: u, 0.1, None, None)
    assert out.shape == (5, 3)


def test_heun_stage_times():
    """Heun reads its input at both ends of the step: at 0 and at dt, in ms."""
    seen: list[float] = []

    def u_of(s):
        seen.append(s)
        return jnp.zeros(1)

    heun(lambda x, theta, u: -x, jnp.ones(1), {}, u_of, 0.25, None, None)
    assert seen == [0.0, 0.25]


def test_rk4_stage_times():
    seen: list[float] = []

    def u_of(s):
        seen.append(s)
        return jnp.zeros(1)

    rk4(lambda x, theta, u: -x, jnp.ones(1), {}, u_of, 0.25, None, None)
    assert seen == [0.0, 0.125, 0.125, 0.25]


class TestStochastic:
    def test_registry(self):
        assert STOCHASTIC.issubset(STEPPERS)

    @pytest.mark.parametrize(
        ("stochastic", "deterministic"), [(euler_maruyama, euler), (heun_stochastic, heun)]
    )
    def test_without_noise_is_the_deterministic_scheme(self, stochastic, deterministic, rng):
        """Bitwise, not approximately: without noise nothing is drawn and nothing is added."""
        dfun = lambda x, theta, u: jnp.sin(x) - 0.3 * x + u  # noqa: E731
        x = jnp.asarray(rng.normal(size=(4, 2)))
        u = jnp.asarray(rng.normal(size=(4, 2)))
        np.testing.assert_array_equal(
            stochastic(dfun, x, {}, lambda s: u, 0.1, None, None),
            deterministic(dfun, x, {}, lambda s: u, 0.1, None, None),
        )

    @pytest.mark.parametrize("stepper", [euler_maruyama, heun_stochastic])
    def test_zero_sigma_draws_nothing_into_the_state(self, stepper, key):
        dfun = lambda x, theta, u: -x + u  # noqa: E731
        x = jnp.ones((3, 2))
        u = jnp.zeros((3, 2))
        sigma = jnp.asarray([[0.0, 1.0]] * 3)
        eta = jax.random.normal(key, x.shape, x.dtype)
        noisy = stepper(dfun, x, {}, lambda s: u, 0.1, sigma, eta)
        quiet = stepper(dfun, x, {}, lambda s: u, 0.1, None, None)
        np.testing.assert_array_equal(noisy[:, 0], quiet[:, 0])
        assert np.all(np.asarray(noisy[:, 1]) != np.asarray(quiet[:, 1]))

    @pytest.mark.parametrize(
        ("stepper", "a", "b"),
        [
            # x' = x (1 - h) + dW
            (euler_maruyama, lambda h: 1 - h, lambda h: 1.0),
            # x' = x (1 - h + h^2 / 2) + dW (1 - h / 2), predictor and corrector sharing dW. A
            # second draw for the corrector would give b^2 = 1 + h^2 / 4 instead.
            (heun_stochastic, lambda h: 1 - h + h * h / 2, lambda h: 1 - h / 2),
        ],
    )
    def test_ou_stationary_variance_of_the_scheme(self, stepper, a, b, key):
        """On dx = -k x dt + sigma dB each scheme is a linear recursion x' = a x + b dW, whose
        stationary variance sigma^2 dt b^2 / (1 - a^2) is exact for the scheme. At h = k dt =
        0.2 the two readings of Heun differ by 25%, so this is what pins the increment to being
        drawn once per step (design.md §4.5)."""
        k, sigma, dt = 1.0, 0.7, 0.2
        n_paths, n_steps = 200_000, 80  # a^(2 n_steps) is below 1e-6: stationary
        h = k * dt
        dfun = lambda x, theta, u: -k * x + u  # noqa: E731
        u = jnp.zeros(n_paths)
        sig = jnp.full(n_paths, sigma)

        @jax.jit
        def run(keys):
            def body(x, kk):
                eta = jax.random.normal(kk, x.shape, x.dtype)
                return stepper(dfun, x, {}, lambda s: u, dt, sig, eta), None

            return jax.lax.scan(body, jnp.zeros(n_paths), keys)[0]

        x = np.asarray(run(jax.random.split(key, n_steps)), dtype=np.float64)
        expected = sigma**2 * dt * b(h) ** 2 / (1 - a(h) ** 2)
        # sqrt(2 / n_paths) is 0.3% relative; this is four of those.
        assert x.var() == pytest.approx(expected, rel=0.013)
        assert x.mean() == pytest.approx(0.0, abs=4 * np.sqrt(expected / n_paths))
