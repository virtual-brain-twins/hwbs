"""End-to-end coupling within one subnetwork: delays, the history, ports and couplings.

References here are either a NumPy recursion doing the same arithmetic as the simulator -- for
checks that hold to round-off -- or an analytic / high-accuracy solution, for accuracy
measurements (design.md §6).
"""

from dataclasses import dataclass, replace
from fractions import Fraction

import jax
import numpy as np
import pytest
import scipy.linalg

import hwbs
from hwbs import coupling, monitors
from hwbs.errors import ConfigurationError
from hwbs.models import Linear
from hwbs.runtime import loop
from hwbs.runtime.state import initial_state
from hwbs.typing import ArrayLike
from reference import convergence_order, linear_dde_solution


def scalar_network(
    size, dt, gamma: ArrayLike = 0.0, a=0.0, method="euler", model=None, **connection
):
    """Scalar linear nodes, dx/dt = (a + gamma) x + u, with one intra-connection x -> x."""
    subnet = hwbs.Subnetwork(
        model or Linear([[a]]),
        name="net",
        size=size,
        parameters={"gamma": gamma},
        method=method,
        dt=dt,
    )
    if connection:
        subnet.add_intra_connections(source="x", target="x", **connection)
    subnet.set_monitors(monitors.Raw("x"))
    return subnet, hwbs.Network([subnet])


def floor_lag(delays, dt):
    """Steps back a floor read lands on: ceil(tau / dt), taken on the decimal tick count."""
    return np.ceil(np.round(np.asarray(delays) / dt, 9)).astype(int)


def trajectory(net, x0, T):
    res = net.simulate(init={"net": np.asarray(x0, dtype=float)[:, None]}, T=T)
    return np.asarray(res["net"][0].data[..., 0])


def euler_reference(M, W, lag, x0, dt, n_steps, post=lambda s: s):
    """x_{k+1} = x_k + dt (M x_k + post(sum_j W_ij x_j(k - lag_ij))), resting at x0 before 0.

    `lag` in steps, per pair. Rows of the result are samples 1 .. n_steps."""
    past = [np.asarray(x0, dtype=float)]
    for k in range(n_steps):
        x = past[-1]
        delayed = np.array(
            [[past[max(k - lag[i, j], 0)][j] for j in range(len(x))] for i in range(len(x))]
        )
        past.append(x + dt * (M @ x + post(np.sum(W * delayed, axis=1))))
    return np.array(past[1:])


class TestDelays:
    @pytest.mark.parametrize(
        ("dt", "spelling", "steps"),
        [
            (0.1, {"delays": 5.0}, 50),
            (0.01, {"delays": 0.07}, 7),
            (0.01, {"delays": 0.29}, 29),
            (0.3, {"delays": 0.9}, 3),
            (0.1, {"lengths": 15.0, "velocity": 3.0}, 50),
            (0.01, {"lengths": 0.21, "velocity": 3.0}, 7),
            # Off the grid, floor reads the sample before: 0.25 ms is 2.5 steps, read as 3.
            (0.1, {"delays": 0.25}, 3),
        ],
    )
    def test_reads_exactly_the_delayed_sample(self, dt, spelling, steps, rtol):
        """Node 1 integrates node 0 delayed, dx1/dt = x0(t - tau), so each Euler increment of x1
        is x0 exactly `steps` samples back -- the initial value before t = 0. A read one sample
        off would be a few percent off."""
        matrix = {
            k: np.array([[0.0, 0.0], [v, 0.0]]) for k, v in spelling.items() if k != "velocity"
        }
        extra = {"velocity": spelling["velocity"]} if "velocity" in spelling else {}
        W = np.array([[0.0, 0.0], [1.0, 0.0]])
        _, net = scalar_network(2, dt, gamma=np.array([-0.3, 0.0]), weights=W, **matrix, **extra)
        n = 3 * steps + 10
        x = trajectory(net, [1.0, 0.0], n * Fraction(str(dt)))
        expected = euler_reference(np.diag([-0.3, 0.0]), W, np.full((2, 2), steps), [1, 0], dt, n)
        np.testing.assert_allclose(x, expected, rtol=rtol, atol=1e-300)

    @pytest.mark.x64
    @pytest.mark.parametrize("method", ["euler", "heun"])
    def test_converges_to_the_dde_solution(self, method):
        """A single delayed node against its reference DDE solution. First order for both:
        the input of a step is held fixed across its stages (modeling.md, §Bridging), so heun
        loses its order to delayed coupling as it does to instantaneous coupling."""
        a, b, tau = -0.5, -1.0, 1.0
        dts = np.array([0.04, 0.02, 0.01, 0.005])
        errors = []
        for dt in dts:
            _, net = scalar_network(1, dt, a=a, method=method, weights=[[b]], delays=[[tau]])
            res = net.simulate(init={"net": [[1.0]]}, T=4.0)
            series = res["net"][0]
            exact = linear_dde_solution(a, b, tau, 1.0, series.time)
            errors.append(np.max(np.abs(np.asarray(series.data[:, 0, 0]) - exact)))
        assert errors[-1] < 5e-3
        assert convergence_order(dts, np.array(errors)) == pytest.approx(1.0, abs=0.1)

    def test_zero_delays_equal_no_delays(self):
        """Bitwise: a delay matrix of zeros reads through the offsets what no delays reads
        directly."""
        W = np.array([[0.0, 1.0, -0.5], [0.3, 0.0, 0.2], [1.0, -1.0, 0.0]])
        x0 = [1.0, 0.5, -0.2]
        _, plain = scalar_network(3, 0.1, gamma=-0.2, weights=W)
        _, zeros = scalar_network(3, 0.1, gamma=-0.2, weights=W, delays=np.zeros((3, 3)))
        np.testing.assert_array_equal(trajectory(plain, x0, 5.0), trajectory(zeros, x0, 5.0))

    def test_lengths_and_velocity_equal_the_delays_they_give(self):
        W = np.array([[0.0, 1.0], [0.5, 0.0]])
        L = np.array([[0.0, 3.0], [1.5, 0.0]])
        _, by_delay = scalar_network(2, 0.1, gamma=-0.2, weights=W, delays=L / 1.5)
        _, by_length = scalar_network(2, 0.1, gamma=-0.2, weights=W, lengths=L, velocity=1.5)
        x0 = [1.0, 0.0]
        np.testing.assert_array_equal(trajectory(by_delay, x0, 8.0), trajectory(by_length, x0, 8.0))

    def test_delays_are_not_compiled_in(self):
        """Networks alike in all but their delays share one compilation: the delays live in
        Params, and only the horizon they are bounded by is structural."""
        model = Linear([[-0.2]])
        W = np.array([[0.0, 1.0], [1.0, 0.0]])
        runs = []
        for tau in (0.5, 1.2):
            _, net = scalar_network(
                2, 0.1, model=model, weights=W, delays=np.full((2, 2), tau), max_delay=2.0
            )
            runs.append(trajectory(net, [1.0, 0.0], 4.0))
            if tau == 0.5:
                compiled = loop.record._cache_size()  # pyright: ignore[reportAttributeAccessIssue]
        assert loop.record._cache_size() == compiled  # pyright: ignore[reportAttributeAccessIssue]
        assert not np.array_equal(runs[0], runs[1])

    @pytest.mark.parametrize(
        ("connection", "horizon"),
        [
            ({}, 2),
            ({"delays": np.full((2, 2), 0.95)}, 10 + 2),
            ({"delays": np.full((2, 2), 0.5), "max_delay": 3.0}, 30 + 2),
            ({"lengths": np.full((2, 2), 3.0), "velocity": 3.0, "min_velocity": 1.0}, 30 + 2),
        ],
    )
    def test_horizon_follows_the_bound(self, connection, horizon):
        _, net = scalar_network(2, 0.1, weights=np.ones((2, 2)), **connection)
        res = net.simulate(init={"net": "zeros"}, T=1.0)
        history = res.final_state.subnets["net"].history
        assert history is not None
        assert history.shape == (horizon, 2, 1)

    def test_no_connection_keeps_no_history(self):
        _, net = scalar_network(2, 0.1)
        res = net.simulate(init={"net": "zeros"}, T=1.0)
        assert res.final_state.subnets["net"].history is None


class TestInstantaneousCoupling:
    """Zero delay reads the source at the reader's own time t_k -- no lag."""

    W = np.array([[0.0, 0.8, -0.3], [-0.6, 0.0, 0.4], [0.5, 0.5, 0.0]])
    gamma = np.array([-0.1, -0.2, -0.3])
    x0 = np.array([1.0, -0.5, 0.25])

    def test_euler_equals_euler_on_the_whole_system(self, rtol):
        """With u frozen per step, Euler cannot tell coupling from dynamics: the result is
        Euler on dx/dt = (diag(gamma) + W) x, to round-off. A one-step lag is O(dt) off."""
        _, net = scalar_network(3, 0.05, gamma=self.gamma, weights=self.W)
        x = trajectory(net, self.x0, 5.0)
        M = np.diag(self.gamma)
        expected = euler_reference(M, self.W, np.zeros((3, 3), int), self.x0, 0.05, 100)
        np.testing.assert_allclose(x, expected, rtol=100 * rtol)

    @pytest.mark.x64
    def test_costs_heun_its_order(self):
        """Measured against the matrix exponential of the whole system, whose coupling is
        re-evaluated at every stage: heun drops to first order (design.md §5)."""
        M = np.diag(self.gamma) + self.W
        dts = np.array([0.04, 0.02, 0.01, 0.005])
        errors = []
        for dt in dts:
            _, net = scalar_network(3, dt, gamma=self.gamma, method="heun", weights=self.W)
            res = net.simulate(init={"net": self.x0[:, None]}, T=2.0)
            series = res["net"][0]
            exact = np.stack([scipy.linalg.expm(M * t) @ self.x0 for t in series.time])
            errors.append(np.max(np.abs(np.asarray(series.data[..., 0]) - exact)))
        assert convergence_order(dts, np.array(errors)) == pytest.approx(1.0, abs=0.1)


class TestPortsAndCouplings:
    W = np.array([[0.0, 1.0, 0.5], [0.2, 0.0, 1.0], [1.0, 0.3, 0.0]])
    x0 = np.array([0.9, -0.4, 0.1])

    def test_post_is_applied_to_the_summed_input(self, rtol):
        """Two connections into one port are summed, then h_post is applied once."""
        subnet, net = scalar_network(3, 0.1, gamma=-0.5, weights=self.W, delays=0.3 * self.W)
        subnet.add_intra_connections(weights=-self.W.T, source="x", target="x")
        subnet.set_post("x", "tanh")
        x = trajectory(net, self.x0, 3.0)

        lag = floor_lag(0.3 * self.W, 0.1)
        past = [self.x0]
        for k in range(30):
            xk = past[-1]
            delayed = np.array(
                [[past[max(k - lag[i, j], 0)][j] for j in range(3)] for i in range(3)]
            )
            summed = np.sum(self.W * delayed, axis=1) + (-self.W.T) @ xk
            past.append(xk + 0.1 * (-0.5 * xk + np.tanh(summed)))
        np.testing.assert_allclose(x, np.array(past[1:]), rtol=100 * rtol)

    def test_post_function(self, rtol):
        subnet, net = scalar_network(3, 0.1, gamma=-0.5, weights=self.W)
        subnet.set_post("x", lambda s: s**3)
        expected = euler_reference(
            np.diag([-0.5] * 3), self.W, np.zeros((3, 3), int), self.x0, 0.1, 20, lambda s: s**3
        )
        np.testing.assert_allclose(trajectory(net, self.x0, 2.0), expected, rtol=100 * rtol)

    @pytest.mark.parametrize(
        ("coupling", "h_pre"),
        [
            (coupling.Difference(), lambda a, b: a - b),
            (coupling.Kuramoto(), lambda a, b: np.sin(a - b)),
            (
                coupling.Sigmoidal(gain=4.0, midpoint=0.2),
                lambda a, b: 1 / (1 + np.exp(-4 * (a - 0.2))),
            ),
        ],
        ids=["difference", "kuramoto", "sigmoidal"],
    )
    def test_shipped_couplings(self, coupling, h_pre, rtol):
        """sum_j w_ij h_pre(x_j(t - tau_ij), x_i(t)): the target term, for the couplings that
        read it, is the current value, never delayed."""
        D = 0.2 * (self.W > 0)
        ref_port = "x" if coupling.needs_target else None
        _, net = scalar_network(
            3, 0.1, gamma=0.0, weights=self.W, delays=D, coupling=coupling, ref_port=ref_port
        )
        x = trajectory(net, self.x0, 3.0)
        lag = floor_lag(D, 0.1)
        past = [self.x0]
        for k in range(30):
            xk = past[-1]
            delayed = np.array(
                [[past[max(k - lag[i, j], 0)][j] for j in range(3)] for i in range(3)]
            )
            past.append(xk + 0.1 * np.sum(self.W * h_pre(delayed, xk[:, None]), axis=1))
        np.testing.assert_allclose(x, np.array(past[1:]), rtol=100 * rtol)

    def test_couplings_are_hashable_values(self):
        """They sit in the static plan: equal parameters, equal couplings, one compilation."""
        assert coupling.Sigmoidal(2.0) == coupling.Sigmoidal(gain=2.0)
        assert hash(coupling.Kuramoto()) == hash(coupling.Kuramoto())
        assert coupling.Sigmoidal(2.0) != coupling.Sigmoidal(3.0)

    @pytest.mark.parametrize("kwargs", [{"gain": float("inf")}, {"midpoint": "0"}])
    def test_sigmoidal_rejects(self, kwargs):
        with pytest.raises(ConfigurationError, match=r"Sigmoidal: .* must be a finite number"):
            coupling.Sigmoidal(**kwargs)

    def test_ref_port_follows_the_coupling(self):
        with pytest.raises(ConfigurationError, match="Kuramoto needs the target's own value"):
            scalar_network(3, 0.1, weights=self.W, coupling=coupling.Kuramoto())
        with pytest.raises(ConfigurationError, match="Sigmoidal does not"):
            scalar_network(3, 0.1, weights=self.W, coupling=coupling.Sigmoidal(), ref_port="x")

    def test_source_ports_are_reduced(self, rtol):
        """pi_src over two ports, into the other port: v' = -v + sum_j W_ij (2 v_j - w_j)."""
        subnet = hwbs.Subnetwork(
            Linear(np.diag([-1.0, -0.5]), state_vars=["v", "w"]),
            name="net",
            size=3,
            method="euler",
            dt=0.1,
        )
        subnet.add_intra_connections(
            weights=self.W, source=["v", "w"], target="w", reduce_ports=[2.0, -1.0]
        )
        subnet.set_monitors(monitors.Raw(["v", "w"]))
        init = np.stack([self.x0, -self.x0], axis=1)
        res = hwbs.Network([subnet]).simulate(init={"net": init}, T=2.0)

        v, w = init[:, 0].copy(), init[:, 1].copy()
        rows = []
        for _ in range(20):
            u = self.W @ (2 * v - w)
            v, w = v + 0.1 * (-v), w + 0.1 * (-0.5 * w + u)
            rows.append(np.stack([v, w], axis=1))
        np.testing.assert_allclose(res["net"][0].data, np.array(rows), rtol=100 * rtol)

    def test_unconnected_port_keeps_the_identity(self):
        subnet, net = scalar_network(3, 0.1)
        subnet.set_post("x", "tanh")
        with pytest.raises(ConfigurationError, match="no coupling targets the port"):
            net.configure()

    def test_post_must_act_elementwise(self):
        subnet, net = scalar_network(3, 0.1, weights=self.W)
        subnet.set_post("x", lambda s: s[:1])
        with pytest.raises(ConfigurationError, match=r"returns shape \(1,\) .* elementwise"):
            net.configure()

    def test_coupling_must_act_elementwise(self):
        @dataclass(frozen=True)
        class Summed:
            needs_target = False

            def pre(self, src, tgt):
                return src.sum(axis=1)

        _, net = scalar_network(3, 0.1, weights=self.W, coupling=Summed())
        with pytest.raises(ConfigurationError, match=r"Summed.pre returns shape \(3,\)"):
            net.configure()


class TestJax:
    def test_grad_with_respect_to_weights(self):
        """The weights are a pytree leaf, differentiable through the delayed gather; checked
        against a central difference."""
        W = np.array([[0.0, 0.5], [0.2, 0.0]])
        _, net = scalar_network(2, 0.1, gamma=-0.3, weights=W, delays=[[0, 0.3], [0.2, 0]])
        plan = net._plan(1.0, None)
        _, structure, params = net._configure_structure()
        start = initial_state(structure, params, {"net": np.array([[1.0], [0.5]])})

        def loss(weights):
            connection = replace(params.connections[0], weights=weights)
            _, out = loop.record(
                structure, plan.run, replace(params, connections=(connection,)), start
            )
            return (out["net"][0] ** 2).sum()

        W0 = params.connections[0].weights
        step = np.zeros((2, 2))
        step[0, 1] = 1e-6 if jax.config.read("jax_enable_x64") else 1e-2
        central = (loss(W0 + step) - loss(W0 - step)) / (2 * step[0, 1])
        assert float(jax.grad(loss)(W0)[0, 1]) == pytest.approx(float(central), rel=1e-3)
