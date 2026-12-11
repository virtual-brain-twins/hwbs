"""Discrete-time models end to end: the recursion, coupling across formalisms and rates, the
three noise sources of a discrete subnetwork, and the bitwise contracts."""

import math

import jax
import numpy as np
import pytest

import hwbs
from hwbs import monitors
from hwbs.errors import ConfigurationError, PortError
from hwbs.models import Linear, ParamSpec, WilsonCowan
from reference import LinearMap


def _discrete(name="ar", size=3, dt=1.0, stochastic=False, **parameters):
    return hwbs.Subnetwork(
        LinearMap(dt=dt, stochastic=stochastic), name=name, size=size, parameters=parameters
    )


def _data(res, name, k=0):
    return np.asarray(res[name][k].data, dtype=np.float64)


class TestSpec:
    def test_input_noise_is_recorded_by_port(self):
        subnet = _discrete()
        before = subnet._revision
        subnet.set_input_noise("u", sigma=[0.1, 0.2, 0.3])
        np.testing.assert_array_equal(subnet.input_noise["u"], [0.1, 0.2, 0.3])
        assert subnet._revision == before + 1

    @pytest.mark.parametrize(
        ("port", "sigma", "error", "match"),
        [
            ("v", 0.1, PortError, r"'v' not among the input ports \['u'\]"),
            ("u", -1.0, ConfigurationError, "input noise on 'u': sigma must be non-negative"),
            ("u", [0.1, 0.2], ConfigurationError, r"sigma has shape \(2,\); expected"),
        ],
    )
    def test_input_noise_rejects(self, port, sigma, error, match):
        subnet = _discrete()
        with pytest.raises(error, match=match):
            subnet.set_input_noise(port, sigma=sigma)
        assert subnet.input_noise == {}

    def test_input_noise_is_for_discrete_models_only(self):
        subnet = hwbs.Subnetwork(WilsonCowan(), name="wc", size=2, method="heun_stochastic", dt=0.1)
        with pytest.raises(
            ConfigurationError, match="input noise is for discrete-time models only"
        ):
            subnet.set_input_noise("e", sigma=0.1)

    def test_state_noise_needs_no_method(self):
        subnet = _discrete()
        subnet.set_state_noise("x", sigma=0.1)
        assert set(subnet.state_noise) == {"x"}

    @pytest.mark.parametrize(
        ("stochastic", "n_eps", "match"),
        [
            (True, 0, r"LinearMap is stochastic but takes no normals per step \(n_eps = 0\)"),
            (True, -1, "LinearMap: n_eps must be a non-negative integer, got -1"),
            (False, 1.0, "LinearMap: n_eps must be a non-negative integer, got 1.0"),
        ],
    )
    def test_n_eps_is_checked(self, stochastic, n_eps, match):
        model = LinearMap(stochastic=stochastic)
        model.n_eps = n_eps
        with pytest.raises(ConfigurationError, match=match):
            hwbs.Subnetwork(model, name="ar", size=2)

    def test_step_shape_is_checked(self):
        class Wrong(LinearMap):
            def step(self, x, theta, u, eps):
                return x[:0]

        subnet = hwbs.Subnetwork(Wrong(), name="w", size=2)
        with pytest.raises(ConfigurationError, match=r"Wrong.step returns shape \(0,\) for one"):
            hwbs.Network([subnet]).configure()


class TestDynamics:
    def test_recursion(self, rtol):
        a = np.array([0.5, -0.9, 1.1])
        subnet = _discrete(a=a)
        subnet.set_monitors(monitors.Raw("x"))
        res = hwbs.Network([subnet]).simulate(init={"ar": {"x": [1.0, 2.0, 3.0]}}, T=10.0)
        k = np.arange(1, 11)[:, None]
        np.testing.assert_allclose(_data(res, "ar")[:, :, 0], a**k * [1.0, 2.0, 3.0], rtol=rtol)
        np.testing.assert_array_equal(res["ar"][0].time, np.arange(1.0, 11.0))

    def test_delayed_coupling(self, rtol):
        """u_k = sum_j W_ij y_j(t_k - tau_ij), the source read at the floor of its grid, the past
        resting at the initial state. A delay of 1.5 steps reads two steps back."""
        a = np.array([0.5, 0.2, -0.3])
        W = np.array([[0.0, 0.4, 0.3], [0.2, 0.0, -0.5], [0.6, 0.1, 0.1]])
        D = np.array([[0.0, 1.5, 1.0], [3.0, 0.0, 0.0], [1.0, 2.0, 2.0]])
        x0 = np.array([1.0, -0.5, 0.25])
        subnet = _discrete(a=a)
        subnet.connect(weights=W, source="x", target="u", delays=D)
        subnet.set_monitors(monitors.Raw("x"))
        n = 20
        res = hwbs.Network([subnet]).simulate(init={"ar": {"x": x0}}, T=float(n))

        xs = [x0]
        for k in range(n):
            back = np.floor(k - D).astype(int)
            past = np.array(
                [[xs[s][j] if s >= 0 else x0[j] for j, s in enumerate(row)] for row in back]
            )
            xs.append(a * xs[k] + (W * past).sum(axis=1))
        np.testing.assert_allclose(_data(res, "ar")[:, :, 0], xs[1:], rtol=rtol, atol=1e-15)

    @pytest.mark.parametrize("bridge", ["floor", "linear"])
    def test_discrete_drives_continuous(self, bridge, rtol):
        """A discrete source at 1 ms read by an integrator at 0.25 ms, dx/dt = u: Euler is exact
        for the input the bridge holds, piecewise constant or piecewise linear in the samples
        y_s = a^s."""
        a, m, dt = 0.8, 4, 0.25
        source = _discrete(size=1, a=a)
        target = hwbs.Subnetwork(Linear([[0.0]]), name="int", size=1, method="euler", dt=dt)
        target.set_monitors(monitors.Raw("x"))
        net = hwbs.Network([source, target])
        net.connect(source=(source, "x"), target=(target, "x"), weights=[[1.0]], bridge=bridge)
        res = net.simulate(init={"ar": {"x": 1.0}, "int": "zeros"}, T=8.0)

        i = np.arange(8 * m)
        s, frac = i // m, (i % m) / m
        held = a**s if bridge == "floor" else a**s + frac * (a ** (s + 1) - a**s)
        np.testing.assert_allclose(_data(res, "int")[:, 0, 0], np.cumsum(dt * held), rtol=rtol)

    def test_continuous_drives_discrete_through_mean(self, rtol):
        """A decaying Euler source at 0.25 ms, x_s = (1 - K dt)^s, read by a discrete target at
        1 ms through `mean`: x_{k+1} = u_k, the mean of the four source samples up to t_k."""
        K, dt = 0.4, 0.25
        source = hwbs.Subnetwork(Linear([[-K]]), name="lin", size=1, method="euler", dt=dt)
        target = _discrete(size=1, a=0.0)
        target.set_monitors(monitors.Raw("x"))
        net = hwbs.Network([source, target])
        net.connect(source=(source, "x"), target=(target, "u"), weights=[[1.0]], bridge="mean")
        res = net.simulate(init={"lin": {"x": 1.0}, "ar": "zeros"}, T=6.0)

        samples = (1 - K * dt) ** np.maximum(np.arange(-3, 21), 0)  # resting before t = 0
        expected = [samples[4 * k : 4 * k + 4].mean() for k in range(6)]
        np.testing.assert_allclose(_data(res, "ar")[:, 0, 0], expected, rtol=rtol)


A = 0.5  # the AR coefficient of the statistics tests
N_NODES = 4000


def _ar_variance(dt, sigma=0.0, sigma_in=0.0, c=0.0, post=None):
    subnet = _discrete(size=N_NODES, dt=dt, stochastic=c > 0, a=A, c=c)
    if sigma:
        subnet.set_state_noise("x", sigma=sigma)
    if sigma_in:
        subnet.set_input_noise("u", sigma=sigma_in)
    if post:
        subnet.connect(weights=np.zeros((N_NODES, N_NODES)), source="x", target="u")
        subnet.set_post("u", post)
    # Samples four steps apart, correlated by A^4 = 0.06.
    subnet.set_monitors(monitors.Subsample("x", dt=4 * dt))
    res = hwbs.Network([subnet]).simulate(init={"ar": "zeros"}, T=200 * dt, warmup=20 * dt)
    return _data(res, "ar").var()


class TestNoise:
    """The stationary variance of x' = A x + noise is the per-step variance of the noise over
    1 - A^2, exactly for the recursion: sqrt(dt) Sigma for state noise, sigma_in for input noise,
    c for the model's own draw."""

    @pytest.mark.parametrize("dt", [0.5, 2.0])
    def test_state_noise_scales_with_sqrt_dt(self, dt):
        assert _ar_variance(dt, sigma=0.3) == pytest.approx(dt * 0.09 / (1 - A**2), rel=0.03)

    @pytest.mark.parametrize("dt", [0.5, 2.0])
    def test_input_noise_is_per_step(self, dt):
        assert _ar_variance(dt, sigma_in=0.3) == pytest.approx(0.09 / (1 - A**2), rel=0.03)

    def test_model_draws(self):
        assert _ar_variance(1.0, c=0.3) == pytest.approx(0.09 / (1 - A**2), rel=0.03)

    def test_the_three_sources_are_independent(self):
        """Each consumer has a key of its own: a shared one would correlate the draws and the
        variances would not add."""
        expected = (2.0 * 0.2**2 + 0.3**2 + 0.25**2) / (1 - A**2)
        got = _ar_variance(2.0, sigma=0.2, sigma_in=0.3, c=0.25)
        assert got == pytest.approx(expected, rel=0.03)

    def test_input_noise_is_added_outside_h_post(self):
        """With tanh as h_post, noise inside it could never exceed one in magnitude."""
        assert _ar_variance(1.0, sigma_in=5.0, post="tanh") == pytest.approx(
            25.0 / (1 - A**2), rel=0.03
        )

    def test_key_derivation(self, rtol):
        """The first step, drawn by hand: the subnetwork key splits into one key per consumer
        present, in the order state, input, model; step j draws with that key and j folded in,
        low 32-bit word then high, the model's normals as `(n_nodes, n_eps)` like the others."""
        n, dt, sigma, sigma_in, c = 3, 2.0, 0.2, 0.3, 0.25
        subnet = _discrete(size=n, dt=dt, stochastic=True, a=A, c=c)
        subnet.set_state_noise("x", sigma=sigma)
        subnet.set_input_noise("u", sigma=sigma_in)
        subnet.set_monitors(monitors.Raw("x"))
        res = hwbs.Network([subnet]).simulate(init={"ar": {"x": 1.0}}, T=dt, key=7)

        dtype = res["ar"][0].data.dtype
        subnet_key = jax.random.split(jax.random.key(7), 1)[0]
        k_state, k_input, k_model = jax.random.split(subnet_key, 3)
        first = lambda k: jax.random.fold_in(jax.random.fold_in(k, 0), 0)  # noqa: E731
        eta_state = jax.random.normal(first(k_state), (n, 1), dtype)
        eta_input = jax.random.normal(first(k_input), (n, 1), dtype)
        eta_model = jax.random.normal(first(k_model), (n, 1), dtype)
        expected = A + sigma_in * eta_input + c * eta_model + math.sqrt(dt) * sigma * eta_state
        np.testing.assert_allclose(res["ar"][0].data[0], expected, rtol=rtol)

    @pytest.mark.parametrize(
        ("configure", "keyed"),
        [
            (lambda s: None, False),
            (lambda s: s.set_input_noise("u", sigma=0.1), True),
            (lambda s: s.set_state_noise("x", sigma=0.1), True),
        ],
    )
    def test_a_key_only_where_something_draws(self, configure, keyed):
        subnet = _discrete()
        configure(subnet)
        res = hwbs.Network([subnet]).simulate(init={"ar": "zeros"}, T=2.0)
        assert (res.final_state.subnets["ar"].key is not None) == keyed

    def test_a_stochastic_model_carries_a_key(self):
        res = hwbs.Network([_discrete(stochastic=True)]).simulate(init={"ar": "zeros"}, T=2.0)
        assert res.final_state.subnets["ar"].key is not None


def mixed_network(order=("rnn", "wc")):
    """A stochastic discrete subnetwork with all three noise sources at 1 ms, and noisy
    Wilson-Cowan nodes at 0.25 ms, coupled both ways with delays through `linear` and `mean`."""
    rnn = hwbs.Subnetwork(
        LinearMap(dt=1.0, stochastic=True),
        name="rnn",
        size=3,
        parameters={"a": [0.5, 0.3, -0.2], "c": 0.1},
    )
    W = np.array([[0.0, 0.4, 0.3], [0.2, 0.0, -0.5], [0.6, 0.1, 0.0]])
    rnn.connect(weights=W, source="x", target="u", delays=2.0 * np.abs(W))
    rnn.set_post("u", "tanh")
    rnn.set_input_noise("u", sigma=[0.05, 0.0, 0.1])
    rnn.set_state_noise("x", sigma=0.02)
    rnn.set_monitors(monitors.Raw("x"), monitors.TemporalAverage("x", dt=2.0))
    wc = hwbs.Subnetwork(WilsonCowan(), name="wc", size=2, method="heun_stochastic", dt=0.25)
    wc.set_state_noise("e", sigma=0.01)
    wc.set_monitors(monitors.Raw(["e", "i"]))
    subnets = {"rnn": rnn, "wc": wc}
    net = hwbs.Network([subnets[name] for name in order])
    net.connect(
        source=(rnn, "x"),
        target=(wc, "e"),
        weights=np.full((2, 3), 0.3),
        delays=[[1.3, 0.2, 2.6], [0.0, 3.1, 1.0]],
        bridge="linear",
    )
    net.connect(
        source=(wc, "e"),
        target=(rnn, "u"),
        weights=np.full((3, 2), 0.5),
        delays=np.full((3, 2), 0.75),
        bridge="mean",
    )
    return net


MIXED_INIT = {"rnn": {"x": [0.1, -0.2, 0.3]}, "wc": {"e": 0.1, "i": 0.05}}


def _all(res):
    return {name: [np.asarray(s.data) for s in res[name]] for name in ("rnn", "wc")}


def _assert_equal(one, other):
    for name in one:
        for a, b in zip(one[name], other[name], strict=True):
            np.testing.assert_array_equal(a, b)


class TestContracts:
    def test_order_independence(self):
        one = mixed_network(("rnn", "wc")).simulate(init=MIXED_INIT, T=12.0, key=3)
        other = mixed_network(("wc", "rnn")).simulate(init=MIXED_INIT, T=12.0, key=3)
        _assert_equal(_all(one), _all(other))

    def test_chained_runs(self):
        net = mixed_network()
        whole = net.simulate(init=MIXED_INIT, T=12.0, key=3)
        first = net.simulate(init=MIXED_INIT, T=6.0, key=3)
        second = net.simulate(state=first.final_state, T=6.0)
        chained = {
            name: [np.concatenate([a, b]) for a, b in zip(f, s, strict=True)]
            for (name, f), s in zip(_all(first).items(), _all(second).values(), strict=True)
        }
        _assert_equal(_all(whole), chained)

    @pytest.mark.parametrize("block", [1, 5])
    def test_the_noise_block_changes_nothing(self, block, rtol):
        """All three noise sources, two rates: 12 supersteps of 1 ms in one block, as configured,
        or one at a time, or in blocks of 5 with a remainder of 2, alike to round-off: each block
        size is compiled to different code (test_noise.py, TestStream)."""
        from test_noise import record_with_block

        net = mixed_network()
        assert net._configure_structure()[1].noise_block > 12
        configured = net.simulate(init=MIXED_INIT, T=12.0, key=3)
        _, outputs = record_with_block(net, MIXED_INIT, 12.0, block, key=3)
        blocked = {name: list(outputs[name]) for name in ("rnn", "wc")}
        for name, series in _all(configured).items():
            for a, b in zip(series, blocked[name], strict=True):
                np.testing.assert_allclose(a, b, rtol=10 * rtol)

    def test_warmup(self):
        net = mixed_network()
        warm = net.simulate(init=MIXED_INIT, T=6.0, warmup=4.0, key=3)
        thrown = net.simulate(init=MIXED_INIT, T=4.0, key=3)
        after = net.simulate(state=thrown.final_state, T=6.0)
        _assert_equal(_all(warm), _all(after))

    def test_adding_input_noise_leaves_other_streams(self):
        """Every subnetwork has its place in the root split, whether or not it draws."""

        def run(noisy):
            net = mixed_network()
            rnn = net.subnetworks[0]
            if not noisy:
                rnn._input_noise.clear()
                rnn._state_noise.clear()
                rnn._revision += 1
            return net.simulate(init=MIXED_INIT, T=12.0, key=3)

        quiet, noisy = run(False), run(True)
        # The WC stream is unchanged; what reaches it through the coupling is not.
        k_quiet = quiet.final_state.subnets["wc"].key
        k_noisy = noisy.final_state.subnets["wc"].key
        assert k_quiet is not None and k_noisy is not None
        np.testing.assert_array_equal(jax.random.key_data(k_quiet), jax.random.key_data(k_noisy))


class TestParameters:
    def test_parameter_spec_reaches_the_model(self):
        class Gained(LinearMap):
            def __init__(self):
                super().__init__()
                self.param_spec = {**self.param_spec, "g": ParamSpec(default=2.0)}

            def step(self, x, theta, u, eps):
                return theta["g"] * x

        subnet = hwbs.Subnetwork(Gained(), name="g", size=2, parameters={"g": [2.0, 3.0]})
        subnet.set_monitors(monitors.Raw("x"))
        res = hwbs.Network([subnet]).simulate(init={"g": {"x": 1.0}}, T=2.0)
        np.testing.assert_array_equal(_data(res, "g")[:, :, 0], [[2.0, 3.0], [4.0, 9.0]])
