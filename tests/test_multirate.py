"""Subnetworks at different rates: the superstep schedule and the bridges (design.md §4.4, §5).

The bridges are pinned by a probe: a source with a known trajectory, read by a target that does
nothing but integrate its input, `dx/dt = u`. Each Euler increment of the target is then the
value the bridge delivered, which is checked against modeling.md §Bridging evaluated in exact
arithmetic -- so a read one sample or one weight off shows as a difference of percents.
"""

import math
from fractions import Fraction

import jax
import jax.numpy as jnp
import numpy as np
import pytest
import scipy.linalg

import hwbs
from hwbs import monitors
from hwbs.errors import ConfigurationError, RateError
from hwbs.models import Linear, WilsonCowan
from hwbs.network.schedule import MAX_SUPERSTEP
from reference import DAMPED_ROTATION, convergence_order

GROWTH = 0.3  # 1/ms: the source grows, so neighbouring samples differ by a few percent
T = 3.0


def _linear(name, dt, a=0.0, size=1):
    subnet = hwbs.Subnetwork(Linear([[a]]), name=name, size=size, method="euler", dt=dt)
    subnet.set_monitors(monitors.Raw("x"))
    return subnet


def probe(dt_src, dt_tgt, **connection):
    """The value delivered to each target step, and the source's own samples."""
    src = _linear("src", dt_src, a=GROWTH)
    tgt = _linear("tgt", dt_tgt)
    net = hwbs.Network([src, tgt])
    net.connect(source=(src, "x"), target=(tgt, "x"), weights=[[1.0]], **connection)
    res = net.simulate(init={"src": [[1.0]], "tgt": "zeros"}, T=T)
    x = np.concatenate([[0.0], res["tgt"][0].data[:, 0, 0]])
    return np.diff(x) / dt_tgt, res["src"][0].data[:, 0, 0]


def delivered(bridge, dt_src, dt_tgt, tau, samples, window=None):
    """modeling.md §Bridging, in exact arithmetic: what target step k reads, for each k.

    `samples[j - 1]` is source sample j; before t = 0 the source rests at 1.
    """
    ds, dt, tau = Fraction(str(dt_src)), Fraction(str(dt_tgt)), Fraction(str(tau))

    def y(j):
        return 1.0 if j <= 0 else float(samples[j - 1])

    values = []
    for k in range(round(Fraction(str(T)) / dt)):
        q = (k * dt - tau) / ds
        match bridge:
            case "floor":
                values.append(y(math.floor(q)))
            case "ceil":
                values.append(y(math.ceil(q)))
            case "nearest":
                values.append(y(math.ceil(q - Fraction(1, 2))))  # ties to the earlier sample
            case "linear":
                lo = math.floor(q)
                frac = float(q - lo)
                values.append(y(lo) if frac == 0 else (1 - frac) * y(lo) + frac * y(lo + 1))
            case "mean":
                width = dt if window is None else Fraction(str(window))
                n_w = max(1, math.floor(width / ds))
                values.append(
                    np.mean([y(lo) for lo in range(math.floor(q) - n_w + 1, math.floor(q) + 1)])
                )
    return np.array(values)


class TestBridges:
    @pytest.mark.parametrize(
        ("bridge", "tau"),
        [
            ("floor", 0.0),
            ("floor", 0.3),
            ("floor", 1.25),
            ("linear", 0.0),
            ("linear", 0.3),
            ("linear", 1.25),
            ("mean", 0.0),
            ("mean", 0.7),
            # Delays of at least one source step, which rounding up needs here (design.md §4.4).
            ("ceil", 0.5),
            ("ceil", 0.7),
            ("nearest", 0.5),
            ("nearest", 0.75),  # ties: (1.5 - 0.75) / 0.5 = 1.5 at k = 15
            ("nearest", 1.3),
        ],
    )
    def test_slow_to_fast(self, bridge, tau, rtol):
        self._check(bridge, 0.5, 0.1, tau, None, rtol)

    @pytest.mark.parametrize(
        ("bridge", "tau", "window"),
        [
            ("floor", 0.0, None),
            ("floor", 0.25, None),
            ("ceil", 0.0, None),
            ("ceil", 0.25, None),
            ("nearest", 0.25, None),
            ("nearest", 0.35, None),
            ("linear", 0.25, None),
            ("mean", 0.0, None),  # the default T_w = dt_tgt: windows tile the source samples
            ("mean", 0.3, None),
            ("mean", 0.0, 0.3),  # windows leaving gaps
            ("mean", 0.2, 1.0),  # overlapping windows, reaching before t = 0
            ("mean", 0.0, 0.05),  # T_w < dt_src: degenerates to floor
        ],
    )
    def test_fast_to_slow(self, bridge, tau, window, rtol):
        self._check(bridge, 0.1, 0.5, tau, window, rtol)

    @pytest.mark.parametrize(
        ("bridge", "tau"), [("linear", 0.25), ("linear", 0.3), ("nearest", 0.25), ("ceil", 0.05)]
    )
    def test_equal_rates(self, bridge, tau, rtol):
        self._check(bridge, 0.1, 0.1, tau, None, rtol)

    def _check(self, bridge, dt_src, dt_tgt, tau, window, rtol):
        connection = {"bridge": bridge, "delays": [[tau]]} if tau else {"bridge": bridge}
        if window is not None:
            connection["window"] = window
        u, samples = probe(dt_src, dt_tgt, **connection)
        n = len(samples)
        # The slower of the two is recorded at its own rate, sample k at its own k-th step.
        np.testing.assert_allclose(
            samples, (1 + GROWTH * dt_src) ** np.arange(1, n + 1), rtol=10 * rtol
        )
        expected = delivered(bridge, dt_src, dt_tgt, tau, samples, window)
        np.testing.assert_allclose(u, expected, rtol=20 * rtol)

    def test_mean_windows_tile_the_source_samples(self, rtol):
        """At the default T_w = dt_tgt each source sample lands in exactly one window: the
        target's increments add up to the source samples, each counted once."""
        u, samples = probe(0.1, 0.5, bridge="mean")
        n_w = 5
        # Step k averages samples (k n_w - n_w, k n_w]; steps 0 .. K-1 cover (-n_w, (K-1) n_w].
        covered = np.concatenate([np.ones(n_w), samples[: (len(u) - 1) * n_w]])
        np.testing.assert_allclose(n_w * np.sum(u), np.sum(covered), rtol=20 * rtol)

    def test_mean_is_the_source_monitor_average(self, rtol):
        """The mean bridge over the target's step is the source's own temporal average over the
        same window: an offline average computed by another code path."""
        src = _linear("src", 0.1, a=GROWTH)
        src.set_monitors(monitors.TemporalAverage("x", dt=0.5))
        tgt = _linear("tgt", 0.5)
        net = hwbs.Network([src, tgt])
        net.connect(source=(src, "x"), target=(tgt, "x"), weights=[[1.0]], bridge="mean")
        res = net.simulate(init={"src": [[1.0]], "tgt": "zeros"}, T=T)
        u = np.diff(np.concatenate([[0.0], res["tgt"][0].data[:, 0, 0]])) / 0.5
        np.testing.assert_allclose(u[1:], res["src"][0].data[:-1, 0, 0], rtol=20 * rtol)

    @pytest.mark.parametrize("bridge", ["ceil", "nearest", "linear", "mean"])
    def test_on_the_grid_every_bridge_is_floor(self, bridge):
        """Delays that are whole source steps, read by a target on the source grid: every bridge
        reads the same sample, bitwise."""

        def run(bridge):
            subnet = hwbs.Subnetwork(WilsonCowan(), name="wc", size=3, method="heun", dt=0.1)
            subnet.add_intra_connections(
                weights=np.full((3, 3), 0.4),
                source="e",
                target="e",
                delays=np.array([[0.0, 0.3, 1.0], [0.1, 0.0, 0.5], [0.7, 0.2, 0.0]]),
                bridge=bridge,
            )
            subnet.set_monitors(monitors.Raw(["e", "i"]))
            res = hwbs.Network([subnet]).simulate(
                init={"wc": {"e": [0.1, 0.4, 0.0], "i": 0.0}}, T=5.0
            )
            return np.asarray(res["wc"][0].data)

        np.testing.assert_array_equal(run(bridge), run("floor"))


class TestCausality:
    """`ceil` and `nearest` must not read a source sample from after the reading step; the
    combination that would is rejected at configure (design.md §4.4)."""

    @pytest.mark.parametrize(
        ("bridge", "tau"),
        # Rounding up reaches past the reader below 0.4 ms here, and nearest only past the
        # midpoint of a source step, below 0.15 ms.
        [("ceil", 0.3), ("ceil", 0.35), ("nearest", 0.1)],
    )
    def test_short_delays_from_a_slower_source_are_rejected(self, bridge, tau):
        src, tgt = _linear("slow", 0.5, size=2), _linear("fast", 0.1, size=2)
        net = hwbs.Network([src, tgt])
        net.connect(
            source=(src, "x"),
            target=(tgt, "x"),
            weights=np.ones((2, 2)),
            delays=[[0.5, 0.6], [tau, 1.0]],
            bridge=bridge,
        )
        with pytest.raises(
            ConfigurationError,
            match=rf"connection 0 of the network \('slow' -> 'fast'\): bridge '{bridge}' would "
            rf"read the source ahead of the target's own time, for the delay of {tau} ms from "
            r"source node 0 to target node 1",
        ):
            net.configure()

    @pytest.mark.parametrize("bridge", ["ceil", "nearest"])
    @pytest.mark.parametrize(
        ("dt_src", "dt_tgt", "tau"),
        [(0.5, 0.1, 0.5), (0.5, 0.1, 0.7), (0.1, 0.5, 0.0), (0.1, 0.1, 0.05)],
    )
    def test_accepted_when_safe(self, bridge, dt_src, dt_tgt, tau):
        """A delay of a whole source step, or a target that only reads on the source grid."""
        src, tgt = _linear("src", dt_src), _linear("tgt", dt_tgt)
        net = hwbs.Network([src, tgt])
        net.connect(
            source=(src, "x"), target=(tgt, "x"), weights=[[1.0]], delays=[[tau]], bridge=bridge
        )
        net.configure()

    def test_nearest_is_exact_about_it(self):
        """Not just a delay of a whole source step: nearest rounds back to the earlier sample
        wherever the read lies before the midpoint, as it does at every phase for 0.3 ms."""
        src, tgt = _linear("slow", 0.5), _linear("fast", 0.1)
        net = hwbs.Network([src, tgt])
        net.connect(
            source=(src, "x"), target=(tgt, "x"), weights=[[1.0]], delays=[[0.3]], bridge="nearest"
        )
        net.configure()

    def test_floor_and_linear_take_any_delay(self):
        for bridge in ("floor", "linear", "mean"):
            src, tgt = _linear("slow", 0.5), _linear("fast", 0.1)
            net = hwbs.Network([src, tgt])
            net.connect(
                source=(src, "x"), target=(tgt, "x"), weights=[[1.0]], delays=[[0.1]], bridge=bridge
            )
            net.configure()

    def test_their_delays_are_compiled_in(self):
        """Static, so the causality check is decidable: they sit in the plan, not in Params."""
        src, tgt = _linear("src", 0.1), _linear("tgt", 0.1)
        net = hwbs.Network([src, tgt])
        net.connect(
            source=(src, "x"), target=(tgt, "x"), weights=[[1.0]], delays=[[0.3]], bridge="ceil"
        )
        net.connect(
            source=(src, "x"), target=(tgt, "x"), weights=[[1.0]], delays=[[0.3]], bridge="linear"
        )
        _, plan, params = net._configure_structure()
        static, dynamic = plan.connections
        assert static.static_delays is not None
        np.testing.assert_array_equal(static.static_delays.array, [[3.0]])
        assert params.connections[0].delays is None
        assert dynamic.static_delays is None
        assert params.connections[1].delays is not None


class TestSchedule:
    def test_bridge_is_required_across_rates(self):
        src, tgt = _linear("src", 0.1), _linear("tgt", 0.2)
        net = hwbs.Network([src, tgt])
        net.connect(source=(src, "x"), target=(tgt, "x"), weights=[[1.0]])
        with pytest.raises(ConfigurationError, match=r"step at different rates, so bridge= is"):
            net.configure()

    def test_superstep_beyond_the_limit_is_rejected(self):
        subnets = [_linear(name, 0.1 * m) for name, m in (("a", 1), ("b", 31), ("c", 37))]
        assert math.lcm(31, 37) > MAX_SUPERSTEP
        with pytest.raises(
            RateError,
            match=r"superstep.* is 1147 base ticks of 0\.1 ms, beyond the limit of 1024: dt of "
            r"subnetwork 'b' = 3\.1 ms and of 'c' = 3\.7 ms",
        ):
            hwbs.Network(subnets).configure()

    def test_run_length_is_a_multiple_of_the_superstep(self):
        net = hwbs.Network([_linear("a", 0.1), _linear("b", 0.4)])
        with pytest.raises(
            RateError, match=r"T = 0\.6 ms is not an integer multiple of the superstep"
        ):
            net.simulate(init={"a": "zeros", "b": "zeros"}, T=0.6)

    def test_each_subnetwork_steps_at_its_own_rate(self, rtol):
        """Uncoupled, each one is exactly its own single-rate run."""
        rates = {"a": 0.1, "b": 0.3, "c": 0.2}
        net = hwbs.Network([_linear(n, dt, a=-0.5) for n, dt in rates.items()])
        res = net.simulate(init={n: [[1.0]] for n in rates}, T=1.2)
        for name, dt in rates.items():
            alone = hwbs.Network([_linear(name, dt, a=-0.5)]).simulate(init={name: [[1.0]]}, T=1.2)
            np.testing.assert_array_equal(res[name][0].data, alone[name][0].data)
            np.testing.assert_allclose(res[name][0].time, dt * np.arange(1, round(1.2 / dt) + 1))


class TestBuffers:
    def test_horizons(self):
        """The history reaches the longest delay plus the widest window; each windowed-mean
        buffer reaches the delays of its own readers."""
        src = _linear("src", 0.1, size=2)
        slow, slower = _linear("slow", 0.5), _linear("slower", 1.0)
        net = hwbs.Network([src, slow, slower])
        net.connect(
            source=(src, "x"),
            target=(slow, "x"),
            weights=np.ones((1, 2)),
            bridge="mean",
            delays=np.full((1, 2), 0.3),
        )
        net.connect(
            source=(src, "x"),
            target=(slower, "x"),
            weights=np.ones((1, 2)),
            bridge="mean",
            window=2.0,
        )
        net.connect(
            source=(src, "x"),
            target=(slow, "x"),
            weights=np.ones((1, 2)),
            bridge="floor",
            delays=np.full((1, 2), 1.0),
        )
        _, plan, _ = net._configure_structure()
        sp = plan.subnet("src")
        assert sp.horizon == 10 + 20 + 2
        assert [(dp.window, dp.horizon) for dp in sp.derived] == [(1, 10 + 2), (5, 3 + 2), (20, 2)]
        state = net.simulate(
            init={"src": "zeros", "slow": "zeros", "slower": "zeros"}, T=2.0
        ).final_state
        assert [d.shape for d in state.subnets["src"].derived] == [(12, 2), (5, 2), (2, 2)]

    def test_derived_means_start_from_an_explicit_history(self, rtol):
        """Step 0 of the target reads the mean of the last n_w entries of the given past."""
        src, tgt = _linear("src", 0.1), _linear("tgt", 0.5)
        net = hwbs.Network([src, tgt])
        net.connect(
            source=(src, "x"), target=(tgt, "x"), weights=[[1.0]], bridge="mean", delays=[[0.1]]
        )
        past = np.arange(1.0, 9.0)[:, None, None]  # horizon 1 + 5 + 2; ends at t = 0
        res = net.simulate(init={"src": [[8.0]], "tgt": "zeros"}, T=0.5, history={"src": past})
        # tau = 0.1: step 0 averages samples -5 .. -1, i.e. entries 2 .. 6 of the past.
        np.testing.assert_allclose(res["tgt"][0].data[0, 0, 0], 0.5 * np.mean(past[2:7]), rtol=rtol)

    def test_default_history_is_a_rested_explicit_one(self):
        def run(explicit):
            src, tgt = _linear("src", 0.1, a=GROWTH), _linear("tgt", 0.5)
            net = hwbs.Network([src, tgt])
            net.connect(source=(src, "x"), target=(tgt, "x"), weights=[[1.0]], bridge="mean")
            history = {"src": np.full((7, 1, 1), 2.0)} if explicit else None
            return net.simulate(init={"src": [[2.0]], "tgt": "zeros"}, T=T, history=history)

        a, b = run(False), run(True)
        np.testing.assert_array_equal(a["tgt"][0].data, b["tgt"][0].data)
        np.testing.assert_array_equal(
            a.final_state.subnets["src"].derived[0], b.final_state.subnets["src"].derived[0]
        )


def three_rates(order):
    """Three noisy-or-not WC subnetworks at 0.1, 0.2 and 0.3 ms (a superstep of 6 ticks), coupled
    through every bridge, listed in `order`."""
    cortex = hwbs.Subnetwork(
        WilsonCowan(),
        name="cortex",
        size=3,
        method="heun_stochastic",
        dt=0.1,
        parameters={"P": [0.5, 1.25, 2.0]},
    )
    thalamus = hwbs.Subnetwork(
        WilsonCowan(), name="thalamus", size=2, method="euler_maruyama", dt=0.2
    )
    striatum = hwbs.Subnetwork(WilsonCowan(), name="striatum", size=2, method="rk4", dt=0.3)
    cortex.add_intra_connections(
        weights=0.3 * np.ones((3, 3)), source="e", target="e", delays=np.full((3, 3), 0.5)
    )
    cortex.set_state_noise("e", sigma=0.02)
    thalamus.set_state_noise("i", sigma=[0.01, 0.03])
    cortex.set_monitors(
        monitors.Raw(["e", "i"]), monitors.TemporalAverage("e", dt=0.6, window=1.2, align="center")
    )
    thalamus.set_monitors(monitors.Raw("e"))
    striatum.set_monitors(monitors.Subsample(["e", "i"], dt=0.6, reduce_ports="mean"))
    by_name = {"cortex": cortex, "thalamus": thalamus, "striatum": striatum}
    net = hwbs.Network([by_name[name] for name in order])
    net.connect(
        source=(cortex, "e"),
        target=(thalamus, "e"),
        weights=[[0.5, 0.25, 0.0], [0.0, 0.5, 0.5]],
        delays=np.full((2, 3), 1.3),
        bridge="mean",
    )
    net.connect(
        source=(thalamus, "e"),
        target=(cortex, "e"),
        weights=0.4 * np.ones((3, 2)),
        delays=np.full((3, 2), 0.25),
        bridge="linear",
    )
    net.connect(
        source=(thalamus, ["e", "i"]),
        target=(striatum, "i"),
        weights=np.eye(2),
        reduce_ports="mean",
        delays=0.4 * np.ones((2, 2)),
        bridge="nearest",
    )
    net.connect(
        source=(striatum, "e"),
        target=(cortex, "e"),
        weights=-0.2 * np.ones((3, 2)),
        bridge="linear",
    )
    net.connect(
        source=(cortex, "i"), target=(striatum, "e"), weights=0.1 * np.ones((2, 3)), bridge="ceil"
    )
    net.connect(
        source=(cortex, "e"),
        target=(striatum, "e"),
        weights=0.1 * np.ones((2, 3)),
        bridge="mean",
        window=0.6,
    )
    return net


ORDERS = (
    ("cortex", "thalamus", "striatum"),
    ("striatum", "cortex", "thalamus"),
    ("thalamus", "striatum", "cortex"),
)
INIT = {
    "cortex": {"e": [0.1, 0.2, 0.0], "i": 0.05},
    "thalamus": {"e": 0.3, "i": [0.0, 0.1]},
    "striatum": "zeros",
}


def _same(a, b):
    for x, y in zip(jax.tree.leaves(a), jax.tree.leaves(b), strict=True):
        if jnp.issubdtype(x.dtype, jax.dtypes.prng_key):
            x, y = jax.random.key_data(x), jax.random.key_data(y)
        np.testing.assert_array_equal(x, y)


def _outputs(res):
    return {name: [np.asarray(s.data) for s in res[name]] for name in INIT}


class TestMultiRateNetwork:
    """The bitwise assertions of design.md §6, across rates and through every bridge."""

    def test_permuting_the_list_changes_nothing(self):
        results = [three_rates(order).simulate(init=INIT, T=6.0, key=4) for order in ORDERS]
        first = results[0]
        assert first["cortex"][0].data.shape == (60, 3, 2)
        assert first["thalamus"][0].data.shape == (30, 2, 1)
        assert first["striatum"][0].data.shape == (10, 2, 1)
        assert np.all(np.isfinite(first["cortex"][0].data))
        for res in results[1:]:
            _same(_outputs(first), _outputs(res))
            _same(first.final_state, res.final_state)

    def test_chained_runs_equal_one_long_run(self):
        net = three_rates(ORDERS[0])
        long = net.simulate(init=INIT, T=12.0)
        first = net.simulate(init=INIT, T=6.0)
        second = net.simulate(state=first.final_state, T=6.0)
        for name in INIT:
            for a, b, c in zip(
                _outputs(long)[name], _outputs(first)[name], _outputs(second)[name], strict=True
            ):
                np.testing.assert_array_equal(a, np.concatenate([b, c]))
        _same(long.final_state, second.final_state)

    def test_warmup_is_a_discarded_run(self):
        net = three_rates(ORDERS[2])
        warmed = net.simulate(init=INIT, T=3.0, warmup=6.0)
        after = net.simulate(state=net.simulate(init=INIT, T=6.0).final_state, T=3.0)
        _same(_outputs(warmed), _outputs(after))

    def test_state_from_another_configuration_is_rejected(self):
        state = three_rates(ORDERS[0]).simulate(init=INIT, T=0.6).final_state
        net = three_rates(ORDERS[0])
        net.connect(
            source=(net.subnetworks[0], "e"),
            target=(net.subnetworks[2], "e"),
            weights=np.ones((2, 3)),
            bridge="mean",
            window=0.4,  # n_w = 4: within the widest window, so the history keeps its size
        )
        with pytest.raises(
            ConfigurationError,
            match=r"holds 4 derived buffer\(s\) for subnetwork 'cortex', which keeps 5",
        ):
            net.simulate(state=state, T=0.6)


@pytest.mark.x64
class TestConvergence:
    """A linear system split across two rates converges to its matrix exponential, at first
    order: the frozen coupling of §5, and, reading the fast half from the slow one, the
    left-endpoint error of the known limitation -- both O(dt)."""

    @pytest.mark.parametrize(
        ("to_fast", "to_slow"), [("floor", "floor"), ("linear", "mean"), ("linear", "floor")]
    )
    def test_first_order(self, to_fast, to_slow):
        A = DAMPED_ROTATION
        x0 = np.array([1.0, 0.0])
        t_end = 2.4
        exact = scipy.linalg.expm(A * t_end) @ x0
        dts = np.array([0.02, 0.01, 0.005, 0.0025])
        errors = []
        for dt in dts:
            fast = hwbs.Subnetwork(Linear([[A[0, 0]]]), name="fast", size=1, method="heun", dt=dt)
            slow = hwbs.Subnetwork(
                Linear([[A[1, 1]]]), name="slow", size=1, method="heun", dt=3 * dt
            )
            net = hwbs.Network([fast, slow])
            net.connect(source=(slow, "x"), target=(fast, "x"), weights=[[A[0, 1]]], bridge=to_fast)
            net.connect(source=(fast, "x"), target=(slow, "x"), weights=[[A[1, 0]]], bridge=to_slow)
            final = net.simulate(init={"fast": [[x0[0]]], "slow": [[x0[1]]]}, T=t_end).final_state
            x = np.array([final.subnets["fast"].x[0, 0], final.subnets["slow"].x[0, 0]])
            errors.append(np.max(np.abs(x - exact)))
        assert convergence_order(dts, np.array(errors)) == pytest.approx(1.0, abs=0.15)
