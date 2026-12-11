"""State noise end to end: statistics against the Ornstein-Uhlenbeck process, the PRNG threading,
and the configuration checks."""

import dataclasses

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import hwbs
from hwbs import monitors, noise
from hwbs.errors import ConfigurationError, PortError
from hwbs.models import Linear, ParamSpec, WilsonCowan

K = 0.5  # 1/ms: relaxation rate of the OU process
SIGMA = 0.3  # ms^-1/2


def ou_network(method="heun_stochastic", dt=0.1, size=4000, sigma=SIGMA, monitor=None):
    """dx = -K x dt + sigma dB, one independent OU process per node."""
    subnet = hwbs.Subnetwork(Linear([[-K]]), name="ou", size=size, method=method, dt=dt)
    subnet.set_state_noise("x", sigma=sigma)
    subnet.set_monitors(monitor or monitors.Raw("x"))
    return hwbs.Network([subnet])


def noisy_delayed_wc_network():
    """Delayed Wilson-Cowan nodes with noise on one population and a lookahead monitor: every
    piece of state a run carries, key included."""
    W = np.array([[0.0, 1.2, 0.4], [0.8, 0.0, 1.0], [0.5, 0.9, 0.0]])
    subnet = hwbs.Subnetwork(
        WilsonCowan(),
        name="wc",
        size=3,
        parameters={"P": [0.5, 1.25, 2.0]},
        method="heun_stochastic",
        dt=0.1,
    )
    subnet.connect(weights=W, source="e", target="e", delays=3.7 * W)
    subnet.set_state_noise("e", sigma=[0.01, 0.02, 0.0])
    subnet.set_monitors(
        monitors.Raw(["e", "i"]), monitors.TemporalAverage("e", dt=1.0, window=2.5, align="center")
    )
    return hwbs.Network([subnet])


def _data(res, name):
    return [np.asarray(s.data) for s in res[name]]


def record_with_block(net, init, T, block, key=0):
    """A recorded run with the noise drawn `block` supersteps at a time, bypassing the
    configured block size: (final state, outputs by subnetwork)."""
    from hwbs.runtime import loop, state

    _, plan, params = net._configure_structure()
    run = net._plan(T, None).run
    start = state.initial_state(plan, params, init, key=key)
    return loop.record(dataclasses.replace(plan, noise_block=block), run, params, start)


class TestStatistics:
    def test_ou_transient_against_analytic(self):
        """Mean x0 e^{-Kt} and variance sigma^2 / 2K (1 - e^{-2Kt}), across nodes, over time."""
        x0 = 1.5
        dt = 0.02
        n = 4000
        res = ou_network(dt=dt, size=n, monitor=monitors.Subsample("x", dt=0.5)).simulate(
            init={"ou": {"x": x0}}, T=6.0
        )
        data = np.asarray(res["ou"][0].data[:, :, 0], dtype=np.float64)
        t = res["ou"][0].time
        mean = x0 * np.exp(-K * t)
        var = SIGMA**2 / (2 * K) * (1 - np.exp(-2 * K * t))
        # Four standard errors of each estimate, n independent paths.
        np.testing.assert_array_less(np.abs(data.mean(axis=1) - mean), 4 * np.sqrt(var / n))
        np.testing.assert_array_less(np.abs(data.var(axis=1) - var), 4 * var * np.sqrt(2 / n))

    @pytest.mark.parametrize(
        ("method", "dt"),
        [
            ("heun_stochastic", 0.05),
            ("heun_stochastic", 0.1),
            ("heun_stochastic", 0.2),
            ("euler_maruyama", 0.01),
            ("euler_maruyama", 0.02),
        ],
    )
    def test_stationary_variance_does_not_depend_on_dt(self, method, dt):
        """sigma is a diffusion coefficient: the stationary variance sigma^2 / 2K holds at every
        dt, to the scheme's own discretization error. Scaling the increment by dt instead of
        sqrt(dt) would move it by a factor dt."""
        n = 4000
        res = ou_network(method=method, dt=dt, size=n, monitor=monitors.Subsample("x", dt=2.0))
        data = np.asarray(
            res.simulate(init={"ou": "zeros"}, T=100.0, warmup=20.0)["ou"][0].data,
            dtype=np.float64,
        )
        # 50 samples, 2 ms apart: nearly independent at K = 0.5 (correlation e^{-1}).
        assert data.var() == pytest.approx(SIGMA**2 / (2 * K), rel=0.02)

    def test_per_node_amplitude_and_per_variable_noise(self):
        """sigma reaches the node and the state variable it was set on, and nothing else: a node
        or a variable without noise follows the deterministic run exactly."""
        A = np.diag([-1.0, -0.5])
        subnet = hwbs.Subnetwork(
            Linear(A, state_vars=["v", "w"]), name="lin", size=3, method="heun_stochastic", dt=0.1
        )
        subnet.set_state_noise("w", sigma=[0.0, 0.1, 0.2])
        subnet.set_monitors(monitors.Raw(["v", "w"]))
        quiet = hwbs.Subnetwork(
            Linear(A, state_vars=["v", "w"]), name="lin", size=3, method="heun", dt=0.1
        )
        quiet.set_monitors(monitors.Raw(["v", "w"]))
        init = {"lin": np.ones((3, 2))}
        noisy = np.asarray(hwbs.Network([subnet]).simulate(init=init, T=5.0)["lin"][0].data)
        exact = np.asarray(hwbs.Network([quiet]).simulate(init=init, T=5.0)["lin"][0].data)
        np.testing.assert_array_equal(noisy[:, :, 0], exact[:, :, 0])
        np.testing.assert_array_equal(noisy[:, 0, 1], exact[:, 0, 1])
        assert np.all(noisy[:, 1:, 1] != exact[:, 1:, 1])
        # A larger sigma, a larger deviation.
        spread = np.abs(noisy[:, :, 1] - exact[:, :, 1]).mean(axis=0)
        assert spread[2] > spread[1]


class TestStream:
    """Bitwise: the noise is a function of the root key and the step count, nothing else.
    The block size changes the compiled code, so that comparison holds to round-off."""

    def test_chained_runs_equal_one_long_run(self):
        net = noisy_delayed_wc_network()
        init = {"wc": {"e": [0.1, 0.2, 0.0], "i": 0.05}}
        long = net.simulate(init=init, T=30.0)
        first = net.simulate(init=init, T=15.0)
        second = net.simulate(state=first.final_state, T=15.0)
        for a, b, c in zip(_data(long, "wc"), _data(first, "wc"), _data(second, "wc"), strict=True):
            np.testing.assert_array_equal(a, np.concatenate([b, c]))
        keys = [res.final_state.subnets["wc"].key for res in (long, second)]
        assert keys[0] is not None and keys[1] is not None
        np.testing.assert_array_equal(jax.random.key_data(keys[0]), jax.random.key_data(keys[1]))

    @pytest.mark.parametrize("block", [1, 7, 300])
    def test_the_noise_block_changes_nothing(self, block, rtol):
        """The block size sets speed alone. 300 supersteps run as 4 blocks of the configured 64
        and a remainder of 44; against one superstep at a time, 7 (a remainder of 6) and the
        whole run as one block, the result is the same, final state included.

        The noise is the same draws; the result is equal to round-off, not bitwise, because
        each block size is compiled to different code, and XLA on CPU may fuse a multiply and an
        add into one FMA in one and not in the other. A wrong draw would be off by the noise.
        """
        net = noisy_delayed_wc_network()
        init = {"wc": {"e": [0.1, 0.2, 0.0], "i": 0.05}}
        assert net._configure_structure()[1].noise_block == 64
        configured = net.simulate(init=init, T=30.0, key=2)
        final, outputs = record_with_block(net, init, 30.0, block, key=2)
        for a, b in zip(_data(configured, "wc"), outputs["wc"], strict=True):
            np.testing.assert_allclose(a, b, rtol=10 * rtol)
        np.testing.assert_allclose(
            configured.final_state.subnets["wc"].x, final.subnets["wc"].x, rtol=10 * rtol
        )

    def test_a_shorter_run_is_a_prefix_of_a_longer_one(self):
        net = noisy_delayed_wc_network()
        init = {"wc": {"e": [0.1, 0.2, 0.0], "i": 0.05}}
        short = net.simulate(init=init, T=13.0)["wc"][0].data
        long = net.simulate(init=init, T=30.0)["wc"][0].data
        np.testing.assert_array_equal(short, long[: len(short)])

    def test_the_noise_ignores_how_ticks_are_numbered(self):
        """A step's noise is indexed on its subnetwork's own grid: an unrelated faster
        subnetwork, which refines the base tick, leaves it as it was."""

        def run(other_dt):
            ou = hwbs.Subnetwork(
                Linear([[-K]]), name="ou", size=3, method="heun_stochastic", dt=0.1
            )
            ou.set_state_noise("x", sigma=SIGMA)
            ou.set_monitors(monitors.Raw("x"))
            other = hwbs.Subnetwork(
                Linear([[-K]]), name="other", size=1, method="heun", dt=other_dt
            )
            net = hwbs.Network([ou, other])
            return net.simulate(init={"ou": "zeros", "other": "zeros"}, T=5.0, key=2)["ou"][0].data

        np.testing.assert_array_equal(run(0.1), run(0.025))

    def test_warmup_is_a_discarded_run(self):
        net = noisy_delayed_wc_network()
        init = {"wc": {"e": [0.1, 0.2, 0.0], "i": 0.05}}
        warmed = net.simulate(init=init, T=10.0, warmup=20.0)
        discarded = net.simulate(init=init, T=20.0)
        after = net.simulate(state=discarded.final_state, T=10.0)
        for a, b in zip(_data(warmed, "wc"), _data(after, "wc"), strict=True):
            np.testing.assert_array_equal(a, b)

    def test_the_key_decides_the_realization(self):
        net = ou_network(size=5)
        run = lambda **kw: np.asarray(net.simulate(init={"ou": "zeros"}, T=1.0, **kw)["ou"][0].data)  # noqa: E731
        default = run()
        np.testing.assert_array_equal(default, run())
        np.testing.assert_array_equal(default, run(key=noise.DEFAULT_SEED))
        np.testing.assert_array_equal(run(key=7), run(key=jax.random.key(7)))
        np.testing.assert_array_equal(run(key=7), run(key=jax.random.PRNGKey(7)))
        assert np.all(run(key=7) != default)

    def test_a_subnetwork_draws_from_its_own_named_stream(self):
        """Keys are split from the root in name-sorted order, whatever the declaration order,
        and every subnetwork has its place whether or not it draws."""
        root = jax.random.key(3)
        one = noise.initial_keys(root, ["thalamus", "cortex", "cerebellum"])
        other = noise.initial_keys(root, ["cortex", "cerebellum", "thalamus"])
        split = jax.random.split(root, 3)
        for name, k in zip(["cerebellum", "cortex", "thalamus"], split, strict=True):
            np.testing.assert_array_equal(jax.random.key_data(one[name]), jax.random.key_data(k))
            np.testing.assert_array_equal(jax.random.key_data(other[name]), jax.random.key_data(k))

    def test_the_subnetwork_stream_is_the_first_split(self):
        """A single subnetwork with state noise alone draws step j from its one consumer key,
        split(split(root, 1)[0], 1)[0], with j folded in as two 32-bit words."""
        dt = 0.1
        res = ou_network(size=3, dt=dt, method="euler_maruyama").simulate(
            init={"ou": "zeros"}, T=dt, key=11
        )
        subnet_key = jax.random.split(jax.random.key(11), 1)[0]
        k_state = jax.random.split(subnet_key, 1)[0]
        first = jax.random.fold_in(jax.random.fold_in(k_state, 0), 0)
        dtype = res["ou"][0].data.dtype
        expected = np.sqrt(dt) * SIGMA * jax.random.normal(first, (3, 1), dtype)
        np.testing.assert_allclose(res["ou"][0].data[0], expected, rtol=1e-6)

    def test_deterministic_network_carries_no_key(self):
        subnet = hwbs.Subnetwork(Linear(), name="lin", size=2, method="heun_stochastic", dt=0.1)
        subnet.set_monitors(monitors.Raw("x"))
        res = hwbs.Network([subnet]).simulate(init={"lin": {"x": 1.0}}, T=1.0)
        assert res.final_state.subnets["lin"].key is None

    @pytest.mark.parametrize(
        ("stochastic", "deterministic"), [("euler_maruyama", "euler"), ("heun_stochastic", "heun")]
    )
    def test_stochastic_method_without_noise(self, stochastic, deterministic):
        def run(method):
            subnet = hwbs.Subnetwork(WilsonCowan(), name="wc", size=3, method=method, dt=0.1)
            subnet.connect(weights=np.ones((3, 3)), source="e", target="e")
            subnet.set_monitors(monitors.Raw(["e", "i"]))
            res = hwbs.Network([subnet]).simulate(init={"wc": {"e": 0.1, "i": 0.0}}, T=5.0)
            return np.asarray(res["wc"][0].data)

        np.testing.assert_array_equal(run(stochastic), run(deterministic))

    def test_vmap_over_keys(self):
        """The key is an ordinary leaf of the state: a batch of realizations is one vmap."""
        from hwbs.runtime import loop, state

        net = ou_network(size=3)
        _, plan, params = net._configure_structure()
        run = net._plan(1.0, None).run
        keys = jax.random.split(jax.random.key(5), 4)
        starts = [state.initial_state(plan, params, {"ou": "zeros"}, key=k) for k in keys]
        batched = jax.tree.map(lambda *xs: jnp.stack(xs), *starts)
        _, outs = jax.vmap(lambda s: loop.record(plan, run, params, s))(batched)
        for k, start in enumerate(starts):
            _, single = loop.record(plan, run, params, start)
            np.testing.assert_allclose(outs["ou"][0][k], single["ou"][0], rtol=1e-6)


class _Driven(hwbs.ContinuousModel):
    """A port that enters its state equation through a gain, not additively."""

    state_vars = ("x",)
    input_ports = ("drive",)
    output_ports = ("x",)
    param_spec = {"g": ParamSpec(default=2.0)}  # noqa: RUF012

    def dfun(self, x, theta, u):
        return -x + theta["g"] * jnp.tanh(u)

    def observe(self, x, theta):
        return x


class TestConfiguration:
    def test_recorded_by_state_variable(self):
        subnet = hwbs.Subnetwork(WilsonCowan(), name="wc", size=2, method="euler_maruyama", dt=0.1)
        before = subnet._revision
        subnet.set_state_noise("i", sigma=[0.1, 0.2])
        subnet.set_state_noise("e", sigma=0.05)
        assert set(subnet.state_noise) == {"e", "i"}
        np.testing.assert_array_equal(subnet.state_noise["e"], [0.05, 0.05])
        assert subnet._revision == before + 2

    def test_a_port_named_like_a_state_variable_does_not_hide_it(self):
        """As in TVB, where a coupling term is named after a state variable: the name means the
        state variable, whatever the port does with its input."""

        class Named(_Driven):
            input_ports = ("x",)

        subnet = hwbs.Subnetwork(Named(), name="d", size=2, method="heun_stochastic", dt=0.1)
        subnet.set_state_noise("x", sigma=0.1)
        assert set(subnet.state_noise) == {"x"}

    @pytest.mark.parametrize(
        ("model", "name", "sigma", "error", "match"),
        [
            (WilsonCowan(), "z", 0.1, PortError, r"'z' is not a state variable \['e', 'i'\]"),
            (_Driven(), "drive", 0.1, PortError, r"'drive' is not a state variable \['x'\]"),
            (WilsonCowan(), "e", -0.1, ConfigurationError, "sigma must be non-negative"),
            (WilsonCowan(), "e", np.nan, ConfigurationError, "sigma must be finite"),
            (WilsonCowan(), "e", [0.1, 0.2, 0.3], ConfigurationError, r"shape \(3,\); expected"),
        ],
    )
    def test_rejects(self, model, name, sigma, error, match):
        subnet = hwbs.Subnetwork(model, name="s", size=2, method="heun_stochastic", dt=0.1)
        with pytest.raises(error, match=match):
            subnet.set_state_noise(name, sigma=sigma)
        assert subnet.state_noise == {}

    @pytest.mark.parametrize(
        ("method", "instead"),
        [
            ("euler", "'euler_maruyama'"),
            ("heun", "'heun_stochastic'"),
            ("rk4", r"one of \['euler_maruyama', 'heun_stochastic'\]"),
        ],
    )
    def test_needs_a_stochastic_method(self, method, instead):
        """Rejected, not silently promoted."""
        subnet = hwbs.Subnetwork(WilsonCowan(), name="wc", size=2, method=method, dt=0.1)
        with pytest.raises(ConfigurationError, match=f"'{method}' is not one; use {instead}"):
            subnet.set_state_noise("e", sigma=0.1)

    def test_key_goes_with_init(self):
        net = ou_network(size=2)
        res = net.simulate(init={"ou": "zeros"}, T=1.0)
        with pytest.raises(ConfigurationError, match="key= goes with init="):
            net.simulate(state=res.final_state, key=1, T=1.0)

    @pytest.mark.parametrize("key", [1.5, True, "seed", jnp.zeros(3, jnp.uint32)])
    def test_key_type(self, key):
        with pytest.raises(TypeError, match="key= must be a single JAX PRNG key"):
            ou_network(size=2).simulate(init={"ou": "zeros"}, T=1.0, key=key)

    def test_state_keys_must_match_the_network(self):
        noisy = ou_network(size=2)
        quiet = hwbs.Subnetwork(Linear([[-K]]), name="ou", size=2, method="heun", dt=0.1)
        quiet.set_monitors(monitors.Raw("x"))
        quiet_net = hwbs.Network([quiet])
        with_key = noisy.simulate(init={"ou": "zeros"}, T=1.0).final_state
        without = quiet_net.simulate(init={"ou": "zeros"}, T=1.0).final_state
        with pytest.raises(ConfigurationError, match="holds no PRNG key for subnetwork 'ou'"):
            noisy.simulate(state=without, T=1.0)
        with pytest.raises(ConfigurationError, match="holds a PRNG key for subnetwork 'ou'"):
            quiet_net.simulate(state=with_key, T=1.0)
