"""Stimuli: known signals of time on input ports, on the simulation clock."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import hwbs
from hwbs import monitors
from hwbs.errors import ConfigurationError, PortError, RateError
from hwbs.models import Linear, WilsonCowan
from hwbs.runtime import loop
from hwbs.stimuli import Constant, Function, Pulse, Sinusoid, TimeSeries
from reference import LinearMap, convergence_order

N = 3


def probe(*stimuli, dt=0.1, size=N, name="p", a=0.0):
    """A network that records its stimuli: with `a = 0`, `x_{k+1} = u_k`, so sample `k + 1`,
    labelled `t_k + dt`, is the input of the step from `t_k`."""
    subnet = hwbs.Subnetwork(LinearMap(dt=dt), name=name, size=size, parameters={"a": a})
    subnet.set_monitors(monitors.Raw("x"))
    subnet.set_stimuli(*stimuli)
    return hwbs.Network([subnet])


def recorded(net, T, name="p", **kwargs):
    """`(t_k, s(t_k))` of a probe: the step times and the input each step received."""
    kwargs.setdefault("init", {name: "zeros"})
    res = net.simulate(T=T, **kwargs)
    series = res[name][0]
    dt = net.subnetworks[0].dt
    return series.time - dt, np.asarray(series.data[:, :, 0], dtype=np.float64)


def _data(res, name):
    return [np.asarray(s.data) for s in res[name]]


class TestSpec:
    @pytest.mark.parametrize(
        "make, error, match",
        [
            (lambda: Constant("nope", value=1.0), PortError, "'nope' not among the input ports"),
            (
                lambda: Constant("u", value=[1.0, 2.0]),
                ConfigurationError,
                r"expected a scalar or \(3,\)",
            ),
            (
                lambda: Constant("u", value=1.0, weights=np.ones(4)),
                ConfigurationError,
                "weights has shape",
            ),
            (
                lambda: Function("u", lambda t: jnp.ones(2)),
                ConfigurationError,
                r"returns shape \(2,\)",
            ),
            (
                lambda: Function("u", lambda t, p: jnp.ones(N), parameters={"a": 1.0}),
                ConfigurationError,
                "for one node",
            ),
            (
                lambda: TimeSeries("u", np.ones((5, 2)), dt=0.1),
                ConfigurationError,
                r"expected \(K,\) or \(K, 3\)",
            ),
            (
                lambda: TimeSeries("u", np.ones(5), dt=0.2),
                ConfigurationError,
                "bridge= is required",
            ),
            (
                lambda: TimeSeries("u", np.ones(5), dt=0.15, bridge="linear"),
                RateError,
                "not multiples",
            ),
        ],
    )
    def test_rejected_when_set(self, make, error, match):
        subnet = hwbs.Subnetwork(LinearMap(dt=0.1), name="p", size=N)
        with pytest.raises(error, match=match):
            subnet.set_stimuli(make())

    @pytest.mark.parametrize(
        "make, error, match",
        [
            (lambda: Constant("u", value=np.inf), ConfigurationError, "must be finite"),
            (
                lambda: Constant("u", value=np.ones((2, 2))),
                ConfigurationError,
                "one value per node",
            ),
            (
                lambda: Pulse("u", amplitude=1.0, onset=0.0, duration=-1.0),
                ConfigurationError,
                "non-negative",
            ),
            (
                lambda: Pulse("u", amplitude=1.0, onset=0.0, duration=1.0, period=0.0),
                ConfigurationError,
                "positive",
            ),
            (
                lambda: Pulse("u", amplitude=1.0, onset=0.0, duration=1.0, count=3),
                ConfigurationError,
                "goes with period",
            ),
            (lambda: TimeSeries("u", [], dt=0.1), ConfigurationError, "K >= 1"),
            (
                lambda: TimeSeries("u", [1.0], dt=0.1, bridge="ceil"),
                ConfigurationError,
                "unknown bridge",
            ),
            (
                lambda: TimeSeries("u", [1.0], dt=0.1, window=0.2),
                ConfigurationError,
                "goes with bridge='mean'",
            ),
            (lambda: Function("u", 3.0), TypeError, "callable"),  # pyright: ignore[reportArgumentType]
        ],
    )
    def test_rejected_when_built(self, make, error, match):
        with pytest.raises(error, match=match):
            make()

    def test_a_stimulus_belongs_to_one_subnetwork(self):
        drive = Constant("u", value=1.0)
        a = hwbs.Subnetwork(LinearMap(), name="a", size=N)
        b = hwbs.Subnetwork(LinearMap(), name="b", size=N)
        a.set_stimuli(drive)
        with pytest.raises(ConfigurationError, match="already set on subnetwork 'a'"):
            b.set_stimuli(drive)
        with pytest.raises(ConfigurationError, match="listed more than once"):
            a.set_stimuli(drive, drive)
        a.set_stimuli()  # released
        b.set_stimuli(drive)
        assert b.stimuli == (drive,)

    def test_set_post_is_allowed_on_a_port_only_a_stimulus_drives(self):
        net = probe(Constant("u", value=2.0))
        net.subnetworks[0].set_post("u", "tanh")
        _, s = recorded(net, T=0.3)
        np.testing.assert_allclose(s, np.tanh(2.0), rtol=1e-6)

    def test_parameters_rejects(self):
        net = probe(Constant("u", value=1.0, name="drive"))
        with pytest.raises(ConfigurationError, match="'stray', which is not in the network"):
            net.simulate(init={"p": "zeros"}, T=0.1, parameters={"stray": {"value": 2.0}})
        with pytest.raises(ConfigurationError, match="unknown entries"):
            net.simulate(init={"p": "zeros"}, T=0.1, parameters={"drive": {"amplitude": 2.0}})
        net = probe(TimeSeries("u", np.ones(4), dt=0.1, name="series"))
        with pytest.raises(ConfigurationError, match=r"expected \(4,\)"):
            net.simulate(init={"p": "zeros"}, T=0.1, parameters={"series": {"values": np.ones(5)}})


class TestTimeCourses:
    def test_pulse_edges_land_on_the_grid(self):
        """At x64 and float32 alike: the edges are decided as grid points, not by rounding."""
        _, s = recorded(probe(Pulse("u", amplitude=1.0, onset=0.3, duration=0.2)), T=1.0)
        np.testing.assert_array_equal(s[:, 0], [0, 0, 0, 1, 1, 0, 0, 0, 0, 0])

    def test_pulse_train(self):
        pulse = Pulse("u", amplitude=2.0, onset=0.2, duration=0.2, period=0.5, count=3)
        _, s = recorded(probe(pulse), T=2.0)
        on = np.zeros(20)
        for start in (2, 7, 12):
            on[start : start + 2] = 2.0
        np.testing.assert_array_equal(s[:, 0], on)

    def test_per_node_timing_and_weights(self):
        pulse = Pulse(
            "u",
            amplitude=[1.0, 2.0, 3.0],
            onset=[0.0, 0.1, 0.2],
            duration=0.1,
            weights=[1.0, 0.0, -1.0],
        )
        _, s = recorded(probe(pulse), T=0.4)
        np.testing.assert_array_equal(s, [[1, 0, 0], [0, 0, 0], [0, 0, -3], [0, 0, 0]])

    def test_sinusoid_and_functions(self, rtol):
        f = 40.0  # Hz
        stimuli = [
            Sinusoid("u", amplitude=2.0, frequency=f, phase=0.5),
            Function("u", lambda t: -2.0 * jnp.sin(2e-3 * jnp.pi * f * t + 0.5)),
        ]
        t, s = recorded(probe(*stimuli, dt=0.5), T=50.0)
        np.testing.assert_allclose(s, 0.0, atol=10 * rtol)
        t, s = recorded(probe(Sinusoid("u", amplitude=2.0, frequency=f, phase=0.5), dt=0.5), T=50.0)
        expected = 2.0 * np.sin(2e-3 * np.pi * f * t + 0.5)
        np.testing.assert_allclose(s, expected[:, None] * np.ones(N), rtol=rtol, atol=rtol)

    def test_function_forms(self, rtol):
        per_node = Function(
            "u",
            lambda t, p: p["a"] * jnp.exp(-t / p["tau"]),
            parameters={"a": [1.0, 2.0, 3.0], "tau": 2.0},
        )
        vector = Function("u", lambda t: jnp.arange(N) * t)
        t, s = recorded(probe(per_node, vector), T=1.0)
        expected = np.array([1.0, 2.0, 3.0]) * np.exp(-t[:, None] / 2.0) + np.arange(N) * t[:, None]
        np.testing.assert_allclose(s, expected, rtol=rtol)

    @pytest.mark.parametrize("bridge", ["floor", "linear", "mean"])
    def test_series_against_numpy(self, bridge, rtol):
        """A series at 0.4 ms, from 0.2 ms, read at a 0.1 ms step."""
        values = np.array([1.0, 4.0, -2.0, 3.0])
        series = TimeSeries("u", values, dt=0.4, start=0.2, bridge=bridge)
        t, s = recorded(probe(series), T=2.4)
        grid = np.arange(-1, len(values) + 1)
        padded = np.concatenate([[0.0], values, [0.0]])
        position = (t - 0.2) / 0.4
        k = np.floor(position + 1e-9).astype(int)
        floor = padded[np.clip(k + 1, 0, len(padded) - 1)] * (k >= -1)
        # `mean` over one step of 0.1 ms covers one sample: it is the floor read.
        expected = np.interp(t, 0.2 + 0.4 * grid, padded) if bridge == "linear" else floor
        np.testing.assert_allclose(s[:, 0], expected, rtol=rtol, atol=rtol)

    def test_series_mean_over_finer_samples(self, rtol):
        values = np.arange(1.0, 21.0)  # at 0.05 ms, from 0
        _, s = recorded(probe(TimeSeries("u", values, dt=0.05, bridge="mean")), T=1.0)
        # The step at t_k averages the samples in (t_k - 0.1, t_k]: two of them.
        k = np.arange(10)
        lower = np.where(2 * k - 1 >= 0, values[np.clip(2 * k - 1, 0, 19)], 0.0)
        np.testing.assert_allclose(s[:, 0], (lower + values[2 * k]) / 2, rtol=rtol)

    def test_series_per_node_and_negative_start(self):
        values = np.arange(12.0).reshape(4, N)
        series = TimeSeries("u", values, dt=0.1, start=-0.2)
        _, s = recorded(probe(series), T=0.3)
        np.testing.assert_array_equal(s, np.concatenate([values[2:], np.zeros((1, N))]))


class TestClock:
    def test_warmup_runs_at_negative_times(self):
        """The pulse lies in the warm-up and is gone by t = 0; what it left is recorded."""
        # a = 0.5 keeps a memory of the pulse.
        net = probe(Pulse("u", amplitude=1.0, onset=-0.3, duration=0.1), a=0.5)
        res = net.simulate(init={"p": "zeros"}, T=0.3, warmup=0.5)
        # The pulse drove the step from -0.3 to -0.2: x(-0.2) = 1, then halving.
        np.testing.assert_array_equal(
            np.asarray(res["p"][0].data[:, 0, 0]), [0.125, 0.0625, 0.03125]
        )
        assert res["p"][0].time[0] == 0.1

    def test_traced_continuation_is_rejected(self):
        net = probe(Constant("u", value=1.0))
        first = net.simulate(init={"p": "zeros"}, T=0.2)
        with pytest.raises(NotImplementedError, match="traced state"):
            jax.jit(lambda s: net.simulate(state=s, T=0.2)["p"][0].data)(first.final_state)


def wc_pair(stimuli, noisy=False, reverse=False):
    """Two Wilson-Cowan subnetworks at different steps, coupled with delays, with noise."""
    W = np.array([[0.0, 1.2, 0.4], [0.8, 0.0, 1.0], [0.5, 0.9, 0.0]])
    method = "heun_stochastic" if noisy else "heun"
    fast = hwbs.Subnetwork(
        WilsonCowan(),
        name="fast",
        size=N,
        method=method,
        dt=0.1,
        parameters={"P": [0.5, 1.25, 2.0]},
    )
    slow = hwbs.Subnetwork(WilsonCowan(), name="slow", size=N, method=method, dt=0.3)
    fast.connect(weights=W, source="e", target="e", delays=2.0 * W)
    for s in (fast, slow):
        s.set_monitors(monitors.Raw(["e", "i"]))
        if noisy:
            s.set_state_noise("e", sigma=0.01)
    fast.set_stimuli(*stimuli["fast"])
    slow.set_stimuli(*stimuli["slow"])
    net = hwbs.Network([slow, fast] if reverse else [fast, slow])
    net.connect(
        source=(fast, "e"),
        target=(slow, "e"),
        weights=W,
        delays=np.full((N, N), 1.0),
        bridge="mean",
    )
    net.connect(
        source=(slow, "e"),
        target=(fast, "i"),
        weights=W,
        delays=np.full((N, N), 0.5),
        bridge="linear",
    )
    return net


def stimuli_of_every_kind():
    return {
        "fast": [
            Pulse("e", amplitude=0.5, onset=1.0, duration=0.7, period=2.0, weights=[1, 0, 1]),
            TimeSeries("i", np.linspace(0, 1, 9), dt=0.6, bridge="linear"),
        ],
        "slow": [Sinusoid("e", amplitude=0.3, frequency=200.0), Constant("i", value=0.2)],
    }


INIT = {"fast": {"e": 0.1, "i": [0.0, 0.1, 0.2]}, "slow": {"e": 0.2, "i": 0.0}}


class TestBitwise:
    def test_constant_equals_the_linear_node_workaround(self):
        """A `Constant` adds what a resting Linear source connected one-to-one adds, when its
        connection is declared after every other into the port."""
        levels = np.array([0.3, 0.6, 0.9])
        W = np.array([[0.0, 1.2, 0.4], [0.8, 0.0, 1.0], [0.5, 0.9, 0.0]])

        def network(stimulated):
            cortex = hwbs.Subnetwork(WilsonCowan(), name="wc", size=N, method="heun", dt=0.1)
            cortex.connect(weights=W, source="e", target="e", delays=2.0 * W)
            cortex.set_monitors(monitors.Raw(["e", "i"]))
            if stimulated:
                cortex.set_stimuli(Constant("e", value=levels))
                return hwbs.Network([cortex]), {}
            drive = hwbs.Subnetwork(Linear(A=[[0.0]]), name="drive", size=N, method="euler", dt=0.1)
            net = hwbs.Network([cortex, drive])
            net.connect(
                source=(drive, "x"),
                target=(cortex, "e"),
                weights=np.eye(N),
            )
            return net, {"drive": {"x": levels}}

        init = {"wc": {"e": 0.1, "i": 0.0}}
        (a, _), (b, extra) = network(True), network(False)
        ra = a.simulate(init=init, T=20.0)
        rb = b.simulate(init={**init, **extra}, T=20.0)
        for x, y in zip(_data(ra, "wc"), _data(rb, "wc"), strict=True):
            np.testing.assert_array_equal(x, y)

    def test_chained_runs_equal_one_long_run(self):
        net = wc_pair(stimuli_of_every_kind(), noisy=True)
        long = net.simulate(init=INIT, T=6.0, warmup=0.6, key=3)
        first = net.simulate(init=INIT, T=2.4, warmup=0.6, key=3)
        second = net.simulate(state=first.final_state, T=3.6)
        for name in ("fast", "slow"):
            for a, b, c in zip(long[name], first[name], second[name], strict=True):
                np.testing.assert_array_equal(a.data, np.concatenate([b.data, c.data]))
                np.testing.assert_array_equal(a.time, np.concatenate([b.time, c.time]))

    def test_permuting_subnetworks_changes_nothing(self):
        res = wc_pair(stimuli_of_every_kind()).simulate(init=INIT, T=3.0)
        out = wc_pair(stimuli_of_every_kind(), reverse=True).simulate(init=INIT, T=3.0)
        for name in ("fast", "slow"):
            for a, b in zip(_data(res, name), _data(out, name), strict=True):
                np.testing.assert_array_equal(a, b)

    def test_parameters_equal_the_spec(self):
        spec = probe(
            Pulse("u", amplitude=[1.0, 2.0, 3.0], onset=0.2, duration=0.3, weights=[0.5, 0.0, 1.0])
        )
        overridden = probe(Pulse("u", amplitude=1.0, onset=0.0, duration=0.1, name="pulse"))
        _, a = recorded(spec, T=1.0)
        _, b = recorded(
            overridden,
            T=1.0,
            parameters={
                "pulse": {
                    "amplitude": [1.0, 2.0, 3.0],
                    "onset": 0.2,
                    "duration": 0.3,
                    "weights": [0.5, 0.0, 1.0],
                }
            },
        )
        np.testing.assert_array_equal(a, b)

    def test_overrides_do_not_recompile(self):
        series = TimeSeries("u", np.ones(10), dt=0.1, name="series")
        drive = Constant("u", value=1.0, name="drive")
        net = probe(series, drive)
        net.simulate(init={"p": "zeros"}, T=1.0)
        compiled = loop.record._cache_size()  # pyright: ignore[reportAttributeAccessIssue]
        _, s = recorded(
            net,
            T=1.0,
            parameters={
                "series": {"values": np.arange(10.0)},
                "drive": {"weights": [0.0, 1.0, 2.0]},
            },
        )
        assert loop.record._cache_size() == compiled  # pyright: ignore[reportAttributeAccessIssue]
        np.testing.assert_array_equal(s, np.arange(10.0)[:, None] + [0.0, 1.0, 2.0])

    def test_zero_weight_nodes_receive_nothing(self):
        stimulated = wc_pair({"fast": [Constant("e", value=0.7, weights=[0, 1, 0])], "slow": []})
        plain = wc_pair({"fast": [], "slow": []})
        # Node 0 and 2 of `fast` feel node 1 only through the coupling, which reads it later:
        # until the shortest path back to them (1.5 ms, through `slow`) has passed, their
        # trajectories are those of no stimulus.
        a = _data(stimulated.simulate(init=INIT, T=0.9), "fast")[0]
        b = _data(plain.simulate(init=INIT, T=0.9), "fast")[0]
        np.testing.assert_array_equal(a[:, [0, 2]], b[:, [0, 2]])
        assert not np.array_equal(a[:, 1], b[:, 1])

    def test_warmup_is_a_discarded_run_earlier_on_the_clock(self):
        values = np.sin(np.arange(30.0))

        def network(start):
            return probe(TimeSeries("u", values, dt=0.1, start=start))

        warmed = network(-1.0).simulate(init={"p": "zeros"}, T=2.0, warmup=1.5)
        net = network(0.5)
        discarded = net.simulate(init={"p": "zeros"}, T=1.5)
        after = net.simulate(state=discarded.final_state, T=2.0)
        np.testing.assert_array_equal(_data(warmed, "p")[0], _data(after, "p")[0])


class TestAccuracy:
    @pytest.mark.x64
    def test_pulse_on_the_grid_keeps_the_order_of_rk4(self):
        """dx/dt = -x/tau + A 1[t0 <= t < t1]: the input is constant over every step, so the
        frozen inputs cost nothing."""
        tau, A, t0, t1, T = 2.0, 1.5, 1.0, 3.0, 6.0

        def exact(t):
            rise = A * tau * (1 - np.exp(-(np.minimum(t, t1) - t0) / tau)) * (t >= t0)
            return np.where(t > t1, rise * np.exp(-(t - t1) / tau), rise)

        errors = []
        dts = np.array([0.2, 0.1, 0.05])
        for dt in dts:
            subnet = hwbs.Subnetwork(
                Linear(A=[[-1 / tau]]), name="lin", size=1, method="rk4", dt=dt
            )
            subnet.set_monitors(monitors.Raw("x"))
            subnet.set_stimuli(Pulse("x", amplitude=A, onset=t0, duration=t1 - t0))
            res = hwbs.Network([subnet]).simulate(init={"lin": "zeros"}, T=T)["lin"][0]
            errors.append(np.max(np.abs(np.asarray(res.data[:, 0, 0]) - exact(res.time))))
        assert convergence_order(dts, np.array(errors)) == pytest.approx(4.0, abs=0.3)

    @pytest.mark.x64
    def test_smooth_stimulus_is_first_order_under_frozen_inputs(self):
        """The documented limitation: held across the stages, a time-varying input costs heun
        its order."""
        tau, A, f = 2.0, 1.0, 100.0  # Hz
        w = 2e-3 * np.pi * f

        def exact(t):
            # x' = -x/tau + A sin(w t), x(0) = 0
            k = 1 / tau
            return A * (k * np.sin(w * t) - w * np.cos(w * t) + w * np.exp(-k * t)) / (k**2 + w**2)

        errors = []
        dts = np.array([0.1, 0.05, 0.025])
        for dt in dts:
            subnet = hwbs.Subnetwork(
                Linear(A=[[-1 / tau]]), name="lin", size=1, method="heun", dt=dt
            )
            subnet.set_monitors(monitors.Raw("x"))
            subnet.set_stimuli(Sinusoid("x", amplitude=A, frequency=f))
            res = hwbs.Network([subnet]).simulate(init={"lin": "zeros"}, T=10.0)["lin"][0]
            errors.append(np.max(np.abs(np.asarray(res.data[:, 0, 0]) - exact(res.time))))
        assert convergence_order(dts, np.array(errors)) == pytest.approx(1.0, abs=0.2)


class TestTransformations:
    def test_vmap_over_amplitude_equals_a_loop(self, rtol):
        pulse = Pulse("e", amplitude=0.5, onset=0.5, duration=1.0, name="pulse")
        net = wc_pair({"fast": [pulse], "slow": []})

        def run(amplitude):
            res = net.simulate(init=INIT, T=3.0, parameters={"pulse": {"amplitude": amplitude}})
            return res["fast"][0].data

        amplitudes = jnp.array([0.0, 0.5, 1.0])
        batched = jax.vmap(run)(amplitudes)
        for k, amplitude in enumerate(amplitudes):
            np.testing.assert_allclose(batched[k], run(amplitude), rtol=rtol, atol=rtol)

    @pytest.mark.x64
    def test_grad_reaches_amplitudes_and_waveforms(self):
        series = TimeSeries("e", np.zeros(20), dt=0.1, name="series")
        pulse = Pulse("i", amplitude=0.0, onset=0.2, duration=0.5, name="pulse")
        net = wc_pair({"fast": [series, pulse], "slow": []})

        def cost(values, amplitude):
            res = net.simulate(
                init=INIT,
                T=3.0,
                parameters={"series": {"values": values}, "pulse": {"amplitude": amplitude}},
            )
            return jnp.sum(res["fast"][0].data[:, :, 0] ** 2)

        values = 0.1 * jnp.sin(jnp.arange(20.0))
        g_values, g_amplitude = jax.grad(cost, argnums=(0, 1))(values, 0.3)
        h = 1e-6
        direction = jnp.cos(jnp.arange(20.0))
        fd = (cost(values + h * direction, 0.3) - cost(values - h * direction, 0.3)) / (2 * h)
        assert float(jnp.dot(g_values, direction)) == pytest.approx(float(fd), rel=1e-5)
        fd = (cost(values, 0.3 + h) - cost(values, 0.3 - h)) / (2 * h)
        assert float(g_amplitude) == pytest.approx(float(fd), rel=1e-5)
