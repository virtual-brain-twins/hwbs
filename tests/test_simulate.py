"""End-to-end: one subnetwork, no delays, raw monitors."""

import jax
import numpy as np
import pytest

import hwbs
from hwbs import monitors
from hwbs.errors import ConfigurationError, RateError
from hwbs.models import Linear, WilsonCowan
from hwbs.runtime import loop
from reference import DAMPED_ROTATION, convergence_order, linear_solution

GAMMA = np.array([0.0, -0.05, -0.2])
X0 = np.array([[1.0, 0.0], [0.0, 1.0], [0.5, -0.5]])


def linear_network(method="heun", dt=0.1, gamma=GAMMA):
    subnet = hwbs.Subnetwork(
        Linear(DAMPED_ROTATION, state_vars=["v", "w"]),
        name="lin",
        size=len(gamma),
        parameters={"gamma": gamma},
        method=method,
        dt=dt,
    )
    subnet.set_monitors(monitors.Raw(["v", "w"]))
    return hwbs.Network([subnet])


def wc_network(size=3, **parameters):
    subnet = hwbs.Subnetwork(
        WilsonCowan(), name="wc", size=size, parameters=parameters, method="heun", dt=0.1
    )
    subnet.set_monitors(monitors.Raw(["e", "i"]), monitors.Raw("e"))
    return hwbs.Network([subnet])


def delayed_wc_network():
    """Wilson-Cowan nodes coupled through their delayed excitatory rates, with a monitor whose
    windows overlap and reach before t = 0: history and monitor ring are both state."""
    W = np.array([[0.0, 1.2, 0.4], [0.8, 0.0, 1.0], [0.5, 0.9, 0.0]])
    subnet = hwbs.Subnetwork(
        WilsonCowan(), name="wc", size=3, parameters={"P": [0.5, 1.25, 2.0]}, method="heun", dt=0.1
    )
    subnet.connect(weights=W, source="e", target="e", delays=3.7 * W)
    subnet.set_post("e", "tanh")
    subnet.set_monitors(
        monitors.Raw(["e", "i"]), monitors.TemporalAverage("e", dt=1.0, window=2.5, align="center")
    )
    return hwbs.Network([subnet])


def _data(res, name="lin"):
    return [np.asarray(s.data) for s in res[name]]


class TestAccuracy:
    def test_linear_against_matrix_exponential(self):
        """Every sample, every node, against its own matrix exponential. Loose enough for
        float32; the x64 convergence test below is what measures the method."""
        res = linear_network(dt=0.01).simulate(init={"lin": X0}, T=5.0)
        series = res["lin"][0]
        for node, gamma in enumerate(GAMMA):
            exact = linear_solution(DAMPED_ROTATION, gamma, X0[node], series.time)
            np.testing.assert_allclose(series.data[:, node, :], exact, atol=1e-4)

    @pytest.mark.x64
    @pytest.mark.parametrize(("method", "order"), [("euler", 1), ("heun", 2)])
    def test_convergence_order_through_the_simulator(self, method, order):
        """Measured over the whole recorded trajectory, so a sample labelled one step off
        would show up as a first-order error and cost heun its order."""
        dts = np.array([0.04, 0.02, 0.01, 0.005])
        errors = []
        for dt in dts:
            res = linear_network(method, dt).simulate(init={"lin": X0}, T=4.0)
            series = res["lin"][0]
            exact = np.stack(
                [
                    linear_solution(DAMPED_ROTATION, g, X0[j], series.time)
                    for j, g in enumerate(GAMMA)
                ],
                axis=1,
            )
            errors.append(np.max(np.abs(np.asarray(series.data) - exact)))
        assert convergence_order(dts, np.array(errors)) == pytest.approx(order, abs=0.1)

    def test_per_node_parameters_reach_their_nodes(self):
        """A heterogeneous subnetwork equals its nodes simulated one at a time: the vmap over
        nodes is a batching of independent nodes and nothing else. Equal up to round-off,
        since a batch of three need not compile to the same kernels as a batch of one."""
        P = np.array([0.5, 1.25, 2.0])
        init = np.array([[0.1, 0.05], [0.2, 0.1], [0.0, 0.3]])
        batched = _data(wc_network(3, P=P).simulate(init={"wc": init}, T=50.0), "wc")[0]
        for node in range(3):
            single = wc_network(1, P=P[node]).simulate(init={"wc": init[node : node + 1]}, T=50.0)
            np.testing.assert_allclose(
                batched[:, node], _data(single, "wc")[0][:, 0], rtol=1e-6, atol=1e-9
            )


class TestResult:
    def test_shapes_labels_and_indexing(self):
        res = wc_network().simulate(init={"wc": "zeros"}, T=20.0)
        assert len(res) == 1
        assert res.names == ("wc",)
        assert res["wc"] is res[0]
        full, e_only = res["wc"]
        assert full.data.shape == (200, 3, 2)
        assert e_only.data.shape == (200, 3, 1)
        # The half-open run (0, T]: the first sample is one step in, the last one is T.
        assert full.time[0] == 0.1
        assert full.time[-1] == 20.0
        assert full.time[2] == 0.3
        np.testing.assert_array_equal(e_only.data[..., 0], full.data[..., 0])
        assert int(res.final_state.n) == 200
        with pytest.raises(KeyError, match=r"no subnetwork 'cortex'; the result holds \['wc'\]"):
            res["cortex"]

    def test_final_state_is_last_sample(self):
        res = linear_network().simulate(init={"lin": X0}, T=1.0)
        np.testing.assert_array_equal(res.final_state.subnets["lin"].x, res["lin"][0].data[-1])

    def test_dtype_follows_jax_default(self):
        res = linear_network().simulate(init={"lin": X0.astype(np.float32)}, T=1.0)
        expected = np.float64 if jax.config.read("jax_enable_x64") else np.float32
        assert res["lin"][0].data.dtype == expected


class TestContinuation:
    """Bitwise: continuing a run is the same arithmetic as not stopping it."""

    def test_chained_runs_equal_one_long_run(self):
        net = linear_network()
        long = net.simulate(init={"lin": X0}, T=6.0)
        first = net.simulate(init={"lin": X0}, T=3.0)
        second = net.simulate(state=first.final_state, T=3.0)
        np.testing.assert_array_equal(
            _data(long)[0], np.concatenate([_data(first)[0], _data(second)[0]])
        )
        np.testing.assert_array_equal(
            long.final_state.subnets["lin"].x, second.final_state.subnets["lin"].x
        )
        assert int(second.final_state.n) == int(long.final_state.n) == 60
        # The labels continue too: the two parts are labelled as the long run is.
        np.testing.assert_array_equal(
            np.concatenate([first["lin"][0].time, second["lin"][0].time]), long["lin"][0].time
        )

    def test_warmup_is_a_discarded_run(self):
        net = wc_network(P=[0.5, 1.25, 2.0])
        init = {"wc": {"e": 0.1, "i": [0.0, 0.1, 0.2]}}
        warmed = net.simulate(init=init, T=20.0, warmup=30.0)
        discarded = net.simulate(init=init, T=30.0)
        after = net.simulate(state=discarded.final_state, T=20.0)
        for a, b in zip(_data(warmed, "wc"), _data(after, "wc"), strict=True):
            np.testing.assert_array_equal(a, b)
        # Labels are relative to the start of the recorded run, not of the warm-up.
        assert warmed["wc"][0].time[0] == 0.1

    def test_chained_runs_with_delays(self):
        net = delayed_wc_network()
        init = {"wc": {"e": [0.1, 0.2, 0.0], "i": 0.05}}
        long = net.simulate(init=init, T=30.0)
        first = net.simulate(init=init, T=15.0)
        second = net.simulate(state=first.final_state, T=15.0)
        for a, b, c in zip(_data(long, "wc"), _data(first, "wc"), _data(second, "wc"), strict=True):
            np.testing.assert_array_equal(a, np.concatenate([b, c]))
        np.testing.assert_array_equal(
            long.final_state.subnets["wc"].history, second.final_state.subnets["wc"].history
        )

    def test_warmup_with_delays(self):
        net = delayed_wc_network()
        init = {"wc": {"e": [0.1, 0.2, 0.0], "i": 0.05}}
        warmed = net.simulate(init=init, T=10.0, warmup=20.0)
        discarded = net.simulate(init=init, T=20.0)
        after = net.simulate(state=discarded.final_state, T=10.0)
        for a, b in zip(_data(warmed, "wc"), _data(after, "wc"), strict=True):
            np.testing.assert_array_equal(a, b)

    def test_explicit_history_reproduces_a_past(self):
        """Restarting from a run's final state, with its last `horizon` observables given in
        time order as the history, is the same run as continuing it -- bitwise, so every entry
        must land in the slot the continuation reads it from."""
        net = delayed_wc_network()
        first = net.simulate(init={"wc": {"e": [0.1, 0.2, 0.0], "i": 0.05}}, T=15.0)
        continued = net.simulate(state=first.final_state, T=10.0)

        buffer = first.final_state.subnets["wc"].history
        assert buffer is not None
        horizon = buffer.shape[0]
        past = _data(first, "wc")[0][-horizon:]  # the raw monitor records every observable
        restarted = net.simulate(
            init={"wc": np.asarray(first.final_state.subnets["wc"].x)},
            history={"wc": past},
            T=10.0,
        )
        # The raw monitor only: a monitor's ring is not history, and a fresh init= starts it
        # from the initial observable.
        np.testing.assert_array_equal(_data(continued, "wc")[0], _data(restarted, "wc")[0])

    def test_derived_history_is_the_rested_past(self):
        net = delayed_wc_network()
        init = np.array([[0.1, 0.05], [0.2, 0.05], [0.0, 0.05]])
        derived = net.simulate(init={"wc": init}, T=10.0)
        horizon = derived.final_state.subnets["wc"].history.shape[0]  # pyright: ignore[reportOptionalMemberAccess]
        given = net.simulate(
            init={"wc": init}, history={"wc": np.broadcast_to(init, (horizon, 3, 2))}, T=10.0
        )
        for a, b in zip(_data(derived, "wc"), _data(given, "wc"), strict=True):
            np.testing.assert_array_equal(a, b)

    def test_initial_condition_spellings_agree(self):
        net = wc_network(size=2)
        runs = [
            net.simulate(init={"wc": np.array([[0.1, 0.2], [0.1, 0.3]])}, T=5.0),
            net.simulate(init={"wc": {"e": 0.1, "i": np.array([0.2, 0.3])}}, T=5.0),
        ]
        np.testing.assert_array_equal(_data(runs[0], "wc")[0], _data(runs[1], "wc")[0])
        zeros = [
            net.simulate(init={"wc": "zeros"}, T=5.0),
            net.simulate(init={"wc": np.zeros((2, 2))}, T=5.0),
        ]
        np.testing.assert_array_equal(_data(zeros[0], "wc")[0], _data(zeros[1], "wc")[0])


class TestCompilation:
    def test_same_T_reuses_the_compiled_run_across_warmups(self):
        """A continuation at the same T, without warm-up, reuses the compilation of the
        warmed-up run."""
        net = linear_network(dt=0.2)
        res = net.simulate(init={"lin": X0}, T=7.0, warmup=1.0)
        compiled = loop.record._cache_size()  # pyright: ignore[reportAttributeAccessIssue]
        net.simulate(state=res.final_state, T=7.0)
        net.simulate(init={"lin": X0}, T=7.0, warmup=2.0)
        assert loop.record._cache_size() == compiled  # pyright: ignore[reportAttributeAccessIssue]

    def test_new_T_recompiles_rather_than_fails(self):
        net = linear_network(dt=0.2)
        a = net.simulate(init={"lin": X0}, T=1.2)
        b = net.simulate(init={"lin": X0}, T=2.4)
        assert b["lin"][0].data.shape[0] == 2 * a["lin"][0].data.shape[0]

    def test_changing_the_spec_invalidates_the_plan(self):
        net = linear_network()
        net.simulate(init={"lin": X0}, T=1.0)
        net.subnetworks[0].set_monitors(monitors.Raw("v"), monitors.Raw("w"))
        res = net.simulate(init={"lin": X0}, T=1.0)
        assert len(res["lin"]) == 2
        assert res["lin"][1].data.shape == (10, 3, 1)


class TestErrors:
    def test_exactly_one_of_init_and_state(self):
        net = linear_network()
        with pytest.raises(ConfigurationError, match="exactly one of init= and state="):
            net.simulate(T=1.0)
        res = net.simulate(init={"lin": X0}, T=1.0)
        with pytest.raises(ConfigurationError, match="exactly one of init= and state="):
            net.simulate(init={"lin": X0}, state=res.final_state, T=1.0)

    @pytest.mark.parametrize(
        ("T", "warmup", "error", "match"),
        [
            (1.05, None, RateError, r"T = 1\.05 ms is not an integer multiple"),
            (1.0, 0.05, RateError, r"warmup = 0\.05 ms"),
            (0.0, None, ConfigurationError, "T must be positive"),
            (1.0, -1.0, ConfigurationError, "warmup must be non-negative"),
        ],
    )
    def test_run_lengths(self, T, warmup, error, match):
        with pytest.raises(error, match=match):
            linear_network(dt=0.1).simulate(init={"lin": X0}, T=T, warmup=warmup)

    def test_decimal_run_length_is_exact(self):
        res = linear_network(dt=0.1).simulate(init={"lin": X0}, T=0.3)
        assert res["lin"][0].data.shape[0] == 3

    @pytest.mark.parametrize(
        ("init", "match"),
        [
            ({}, r"no initial condition for \['lin'\]"),
            ({"lin": X0, "other": X0}, r"unknown subnetwork\(s\) \['other'\]"),
            ({"lin": X0[:2]}, r"init\['lin'\] has shape \(2, 2\); expected .* \(3, 2\)"),
            ({"lin": {"v": 0.0}}, r"missing \['w'\]"),
            ({"lin": {"v": 0.0, "w": 0.0, "z": 1.0}}, r"unknown \['z'\]"),
            ({"lin": {"v": np.zeros(2), "w": 0.0}}, r"init\['lin'\]\['v'\] has shape \(2,\)"),
            ({"lin": "ones"}, "the only named initial condition is 'zeros'"),
        ],
    )
    def test_initial_conditions(self, init, match):
        with pytest.raises(ConfigurationError, match=match):
            linear_network().simulate(init=init, T=1.0)

    @pytest.mark.parametrize(
        ("history", "match"),
        [
            (
                {"wc": np.zeros((5, 3, 2))},
                r"history\['wc'\] has shape \(5, 3, 2\); expected .* = \(47, 3, 2\)",
            ),
            ({"wc": np.full((47, 3, 2), np.nan)}, r"history\['wc'\] must be finite"),
            ({"thalamus": np.zeros((47, 3, 2))}, r"unknown subnetwork\(s\) \['thalamus'\]"),
            ([np.zeros((47, 3, 2))], "history= must be a dict"),
        ],
    )
    def test_explicit_history(self, history, match):
        with pytest.raises(ConfigurationError, match=match):
            delayed_wc_network().simulate(init={"wc": "zeros"}, history=history, T=1.0)

    def test_history_needs_init_and_a_reader(self):
        net = delayed_wc_network()
        res = net.simulate(init={"wc": "zeros"}, T=1.0)
        with pytest.raises(ConfigurationError, match="history= goes with init="):
            net.simulate(state=res.final_state, history={"wc": np.zeros((47, 3, 2))}, T=1.0)
        with pytest.raises(ConfigurationError, match=r"given for \['lin'\], but no connection"):
            linear_network().simulate(init={"lin": X0}, history={"lin": np.zeros((2, 3, 2))}, T=1.0)

    def test_init_must_be_by_name(self):
        with pytest.raises(ConfigurationError, match="must be a dict"):
            linear_network().simulate(init=[X0], T=1.0)  # type: ignore[arg-type]

    def test_state_from_another_network(self):
        res = wc_network().simulate(init={"wc": "zeros"}, T=1.0)
        with pytest.raises(ConfigurationError, match=r"holds subnetworks \['wc'\]"):
            linear_network().simulate(state=res.final_state, T=1.0)
        other = linear_network(gamma=np.zeros(2)).simulate(init={"lin": "zeros"}, T=1.0)
        with pytest.raises(
            ConfigurationError,
            match=r"a state for subnetwork 'lin' of shape \(2, 2\); expected \(3, 2\)",
        ):
            linear_network().simulate(state=other.final_state, T=1.0)
        # Same subnetwork, but a delayed connection now needs a history the state lacks.
        with pytest.raises(
            ConfigurationError, match=r"a history for subnetwork 'wc' of shape None"
        ):
            delayed_wc_network().simulate(state=res.final_state, T=1.0)
        with pytest.raises(ConfigurationError, match="final_state of an earlier result"):
            linear_network().simulate(state=X0, T=1.0)  # type: ignore[arg-type]
