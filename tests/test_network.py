"""Several subnetworks at a common rate: `Network.connect`, and the two assertions that pin it
(design.md §6) -- zero-delay coupling has no lag, and the subnetwork list's order changes
nothing."""

import jax
import numpy as np
import pytest
import scipy.linalg

import hwbs
from hwbs import monitors
from hwbs.errors import ConfigurationError, PortError
from hwbs.models import Linear, WilsonCowan
from reference import convergence_order

DT = 0.1


def _wc(name, size, method="heun", **kwargs):
    return hwbs.Subnetwork(WilsonCowan(), name=name, size=size, method=method, dt=DT, **kwargs)


def _data(res, name):
    return [np.asarray(s.data) for s in res[name]]


class TestSplitEqualsMerged:
    """Zero-delay coupling has no lag: two subnetworks equal the same nodes in one subnetwork,
    their links as intra-connections, for every stepper. Intra and inter connections are one
    mechanism and `u` is frozen per step either way, so a difference beyond round-off is an
    off-by-one in the history read. Round-off and not bitwise: splitting changes the summation
    order of the coupling (design.md §6).
    """

    N_A, N_B = 4, 3
    N = N_A + N_B
    A, B = slice(0, N_A), slice(N_A, N)

    def networks(self, rng, method, delays):
        """The same WC nodes as one subnetwork and as two: e -> e directly, and [e, i] -> i
        through pi_src, so both ports sum over both subnetworks."""
        W_e, W_i = rng.uniform(-1.0, 1.0, (2, self.N, self.N)) / self.N
        P = rng.uniform(0.5, 2.0, self.N)
        D = rng.choice([0.0, 0.1, 0.25, 0.7], (self.N, self.N)) if delays else None
        pi = [1.0, -0.5]

        def delay(rows, cols):
            return None if D is None else D[rows, cols]

        def intra(s, rows):
            s.add_intra_connections(
                source="e", target="e", weights=W_e[rows, rows], delays=delay(rows, rows)
            )
            s.add_intra_connections(
                source=["e", "i"],
                target="i",
                reduce_ports=pi,
                weights=W_i[rows, rows],
                delays=delay(rows, rows),
            )
            s.set_monitors(monitors.Raw(["e", "i"]))

        merged = _wc("all", self.N, method, parameters={"P": P})
        intra(merged, slice(None))

        a = _wc("a", self.N_A, method, parameters={"P": P[self.A]})
        b = _wc("b", self.N_B, method, parameters={"P": P[self.B]})
        intra(a, self.A)
        intra(b, self.B)
        split = hwbs.Network([a, b])
        for (src, cols), (tgt, rows) in (((a, self.A), (b, self.B)), ((b, self.B), (a, self.A))):
            split.connect(
                source=(src, "e"),
                target=(tgt, "e"),
                weights=W_e[rows, cols],
                delays=delay(rows, cols),
            )
            split.connect(
                source=(src, ["e", "i"]),
                target=(tgt, "i"),
                reduce_ports=pi,
                weights=W_i[rows, cols],
                delays=delay(rows, cols),
            )
        return hwbs.Network([merged]), split

    @pytest.mark.parametrize("method", ["euler", "heun", "rk4"])
    @pytest.mark.parametrize("delays", [False, True], ids=["zero delay", "delayed"])
    def test_to_round_off(self, rng, rtol, method, delays):
        merged, split = self.networks(rng, method, delays)
        x0 = rng.uniform(0.0, 0.3, (self.N, 2))
        one = merged.simulate(init={"all": x0}, T=10.0)
        two = split.simulate(init={"a": x0[self.A], "b": x0[self.B]}, T=10.0)
        expected = _data(one, "all")[0]
        assert np.all(np.isfinite(expected)) and np.ptp(expected) > 0.1
        np.testing.assert_allclose(
            np.concatenate([_data(two, "a")[0], _data(two, "b")[0]], axis=1),
            expected,
            rtol=100 * rtol,
            atol=100 * rtol,
        )


class TestCouplingCostsTheOrder:
    """The frozen input costs a multi-stage stepper its order, and a link between subnetworks
    no more and no less than the same link within one (design.md §5). An accuracy measurement,
    against the matrix exponential, whose coupling is re-evaluated at every stage."""

    W = np.array([[0.0, 0.8, -0.3], [-0.6, 0.0, 0.4], [0.5, 0.5, 0.0]])
    gamma = np.array([-0.1, -0.2, -0.3])
    x0 = np.array([1.0, -0.5, 0.25])

    def run(self, method, dt, layout):
        """Scalar linear nodes, dx/dt = gamma x + W x, as one subnetwork or split 1 + 2."""
        groups = {"intra": [slice(0, 3)], "split": [slice(0, 1), slice(1, 3)]}[layout]
        subnets = []
        for k, nodes in enumerate(groups):
            s = hwbs.Subnetwork(
                Linear([[0.0]]),
                name=f"s{k}",
                size=nodes.stop - nodes.start,
                parameters={"gamma": self.gamma[nodes]},
                method=method,
                dt=dt,
            )
            s.add_intra_connections(weights=self.W[nodes, nodes], source="x", target="x")
            s.set_monitors(monitors.Raw("x"))
            subnets.append(s)
        net = hwbs.Network(subnets)
        for (i, rows), (j, cols) in ((a, b) for a in enumerate(groups) for b in enumerate(groups)):
            if i != j:
                net.connect(
                    source=(subnets[j], "x"), target=(subnets[i], "x"), weights=self.W[rows, cols]
                )
        init = {s.name: self.x0[nodes, None] for s, nodes in zip(subnets, groups, strict=True)}
        res = net.simulate(init=init, T=2.0)
        x = np.concatenate([np.asarray(res[s.name][0].data[..., 0]) for s in subnets], axis=1)
        return res[subnets[0].name][0].time, x

    @pytest.mark.x64
    @pytest.mark.parametrize("method", ["heun", "rk4"])
    def test_first_order_either_way(self, method):
        M = np.diag(self.gamma) + self.W
        dts = np.array([0.04, 0.02, 0.01, 0.005])
        errors = {"intra": [], "split": []}
        for dt in dts:
            for layout, errs in errors.items():
                t, x = self.run(method, dt, layout)
                exact = np.stack([scipy.linalg.expm(M * tk) @ self.x0 for tk in t])
                errs.append(np.max(np.abs(x - exact)))
        for errs in errors.values():
            assert convergence_order(dts, np.array(errs)) == pytest.approx(1.0, abs=0.1)
        np.testing.assert_allclose(errors["split"], errors["intra"], rtol=1e-6)


def three_subnetworks(order, key_noise=True):
    """Three delayed, coupled subnetworks, two of them noisy, listed in `order`; the connections
    are declared in a fixed order whatever the list."""
    cortex = _wc("cortex", 3, "heun_stochastic", parameters={"P": [0.5, 1.25, 2.0]})
    thalamus = _wc("thalamus", 2, "euler_maruyama")
    striatum = _wc("striatum", 2, "rk4")
    cortex.add_intra_connections(
        weights=0.3 * np.ones((3, 3)), source="e", target="e", delays=np.full((3, 3), 0.5)
    )
    if key_noise:
        cortex.set_state_noise("e", sigma=0.02)
        thalamus.set_state_noise("i", sigma=[0.01, 0.03])
    cortex.set_monitors(
        monitors.Raw(["e", "i"]), monitors.TemporalAverage("e", dt=1.0, window=2.0, align="center")
    )
    thalamus.set_monitors(monitors.Raw("e"))
    striatum.set_monitors(monitors.Raw(["e", "i"], reduce_ports="mean"))
    by_name = {"cortex": cortex, "thalamus": thalamus, "striatum": striatum}
    net = hwbs.Network([by_name[name] for name in order])
    net.connect(
        source=(cortex, "e"),
        target=(thalamus, "e"),
        weights=[[0.5, 0.25, 0.0], [0.0, 0.5, 0.5]],
        delays=np.full((2, 3), 1.3),
    )
    net.connect(source=(thalamus, "e"), target=(cortex, "e"), weights=0.4 * np.ones((3, 2)))
    net.connect(
        source=(thalamus, ["e", "i"]),
        target=(striatum, "i"),
        weights=np.eye(2),
        reduce_ports="mean",
        delays=0.2 * np.ones((2, 2)),
    )
    net.connect(source=(striatum, "e"), target=(cortex, "e"), weights=-0.2 * np.ones((3, 2)))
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


class TestOrderIndependence:
    """Permuting the subnetwork list changes nothing, bitwise -- with noise on, which is what
    tests the name-sorted key derivation (design.md §4.5)."""

    def test_permuting_the_list_changes_nothing(self):
        results = [three_subnetworks(order).simulate(init=INIT, T=10.0, key=4) for order in ORDERS]
        first = results[0]
        assert first["cortex"][0].data.shape == (100, 3, 2)
        for res, order in zip(results[1:], ORDERS[1:], strict=True):
            assert res.names == order
            for name in INIT:
                for a, b in zip(_data(first, name), _data(res, name), strict=True):
                    np.testing.assert_array_equal(a, b)
                s, t = first.final_state.subnets[name], res.final_state.subnets[name]
                np.testing.assert_array_equal(s.x, t.x)
                assert (s.key is None) == (t.key is None) == (name == "striatum")
                if s.key is not None:
                    assert t.key is not None
                    np.testing.assert_array_equal(
                        jax.random.key_data(s.key), jax.random.key_data(t.key)
                    )

    def test_each_noisy_subnetwork_has_its_own_stream(self):
        """Two subnetworks alike in all but name draw different increments."""
        subnets = [_wc(name, 2, "euler_maruyama") for name in ("left", "right")]
        for s in subnets:
            s.set_state_noise("e", sigma=0.1)
            s.set_monitors(monitors.Raw("e"))
        res = hwbs.Network(subnets).simulate(init={"left": "zeros", "right": "zeros"}, T=1.0)
        assert np.all(_data(res, "left")[0] != _data(res, "right")[0])


class TestContinuation:
    """Chained runs and warm-up across several subnetworks, noise included (design.md §6)."""

    def test_chained_runs_equal_one_long_run(self):
        net = three_subnetworks(ORDERS[0])
        long = net.simulate(init=INIT, T=20.0)
        first = net.simulate(init=INIT, T=10.0)
        second = net.simulate(state=first.final_state, T=10.0)
        for name in INIT:
            for a, b, c in zip(
                _data(long, name), _data(first, name), _data(second, name), strict=True
            ):
                np.testing.assert_array_equal(a, np.concatenate([b, c]))

    def test_warmup_is_a_discarded_run(self):
        net = three_subnetworks(ORDERS[1])
        warmed = net.simulate(init=INIT, T=5.0, warmup=10.0)
        after = net.simulate(state=net.simulate(init=INIT, T=10.0).final_state, T=5.0)
        for name in INIT:
            for a, b in zip(_data(warmed, name), _data(after, name), strict=True):
                np.testing.assert_array_equal(a, b)


class TestConnect:
    def test_is_add_intra_connections_when_source_is_target(self):
        W = np.array([[0.0, 1.0, 0.5], [0.2, 0.0, 1.0], [1.0, 0.3, 0.0]])

        def run(through_network):
            s = _wc("wc", 3)
            s.set_monitors(monitors.Raw(["e", "i"]))
            net = hwbs.Network([s])
            spec = {"weights": W, "delays": 0.4 * W}
            if through_network:
                net.connect(source=(s, "e"), target=(s, "e"), **spec)
            else:
                s.add_intra_connections(source="e", target="e", **spec)
            return _data(net.simulate(init={"wc": {"e": 0.1, "i": 0.0}}, T=5.0), "wc")[0]

        np.testing.assert_array_equal(run(True), run(False))

    def test_reads_exactly_the_delayed_sample(self, rtol):
        """Node b integrates node a delayed, db/dt = a(t - tau), across two subnetworks: each
        Euler increment of b is a exactly `tau / dt` samples back -- its initial value before
        t = 0. A read one sample off would be a few percent off."""
        tau, steps = 0.7, 7
        a = hwbs.Subnetwork(Linear([[-0.3]]), name="a", size=1, method="euler", dt=DT)
        b = hwbs.Subnetwork(Linear([[0.0]]), name="b", size=1, method="euler", dt=DT)
        for s in (a, b):
            s.set_monitors(monitors.Raw("x"))
        net = hwbs.Network([a, b])
        net.connect(source=(a, "x"), target=(b, "x"), weights=[[1.0]], delays=[[tau]])
        n = 3 * steps
        res = net.simulate(init={"a": [[1.0]], "b": "zeros"}, T=n * DT)

        xa = np.concatenate([[1.0], (1 - 0.3 * DT) ** np.arange(1, n + 1)])
        delayed = xa[np.maximum(np.arange(n) - steps, 0)]
        np.testing.assert_allclose(res["a"][0].data[:, 0, 0], xa[1:], rtol=rtol)
        np.testing.assert_allclose(res["b"][0].data[:, 0, 0], DT * np.cumsum(delayed), rtol=rtol)

    def test_history_is_kept_by_the_sources_read(self):
        """A subnetwork read only from another keeps a history sized by that connection; one
        read by nothing keeps none."""
        a, b = _wc("a", 2), _wc("b", 3)
        net = hwbs.Network([a, b])
        net.connect(
            source=(a, "e"), target=(b, "e"), weights=np.ones((3, 2)), delays=np.ones((3, 2))
        )
        state = net.simulate(init={"a": "zeros", "b": "zeros"}, T=1.0).final_state
        assert state.subnets["a"].history is not None
        assert state.subnets["a"].history.shape == (10 + 2, 2, 2)
        assert state.subnets["b"].history is None

    def test_invalidates_the_plan(self):
        a, b = _wc("a", 2), _wc("b", 2)
        for s in (a, b):
            s.set_monitors(monitors.Raw("e"))
        net = hwbs.Network([a, b])
        init = {"a": {"e": 0.5, "i": 0.0}, "b": "zeros"}
        before = _data(net.simulate(init=init, T=1.0), "b")[0]
        net.connect(source=(a, "e"), target=(b, "e"), weights=np.ones((2, 2)))
        after = _data(net.simulate(init=init, T=1.0), "b")[0]
        assert not np.array_equal(before, after)
        assert len(net.connections) == 1

    @pytest.mark.parametrize(
        ("source", "target", "kwargs", "error", "match"),
        [
            (
                ("c", "e"),
                ("b", "e"),
                {},
                ConfigurationError,
                r"connection 0 of the network: source subnetwork 'c' is not part of this network",
            ),
            (("a", "e"), ("c", "e"), {}, ConfigurationError, "target subnetwork 'c' is not part"),
            (
                ("a", "E"),
                ("b", "e"),
                {},
                PortError,
                r"connection 0 of the network \('a' -> 'b'\): source: \['E'\] not among",
            ),
            (("a", "e"), ("b", "x"), {}, PortError, r"target 'x' not among the input ports"),
            (("a", ["e", "i"]), ("b", "e"), {}, ConfigurationError, "reduce_ports= is required"),
            (
                ("a", "e"),
                ("b", "e"),
                {"weights": np.ones((2, 3))},
                ConfigurationError,
                r"weights has shape \(2, 3\); expected \(n_tgt, n_src\) = \(3, 2\)",
            ),
            (
                ("a", "e"),
                ("b", "e"),
                {"bridge": "mean"},
                NotImplementedError,
                "'mean' is not supported yet",
            ),
        ],
    )
    def test_rejects(self, source, target, kwargs, error, match):
        a, b, c = _wc("a", 2), _wc("b", 3), _wc("c", 1)
        net = hwbs.Network([a, b])
        by_name = {"a": a, "b": b, "c": c}
        kwargs = {"weights": np.ones((3, 2))} | kwargs
        with pytest.raises(error, match=match):
            net.connect(
                source=(by_name[source[0]], source[1]),
                target=(by_name[target[0]], target[1]),
                **kwargs,
            )
        assert net.connections == ()

    def test_endpoints_are_pairs(self):
        a, b = _wc("a", 2), _wc("b", 2)
        net = hwbs.Network([a, b])
        with pytest.raises(TypeError, match=r"source= must be a pair \(subnetwork, port\)"):
            net.connect(source=a, target=(b, "e"), weights=np.ones((2, 2)))  # type: ignore[arg-type]
        with pytest.raises(TypeError, match=r"target= must be a pair"):
            net.connect(source=(a, "e"), target=("b", "e"), weights=np.ones((2, 2)))  # type: ignore[arg-type]

    def test_different_rates_are_not_supported_yet(self):
        slow = hwbs.Subnetwork(WilsonCowan(), name="slow", size=1, method="heun", dt=0.2)
        net = hwbs.Network([_wc("fast", 1), slow])
        with pytest.raises(
            NotImplementedError,
            match=r"different rates are not supported yet \('fast' at 0\.1 ms, 'slow' at 0\.2 ms\)",
        ):
            net.configure()

    def test_rates_must_still_be_commensurate(self):
        """The rate check of configure() comes first: it is a real error, not a later stage."""
        slow = hwbs.Subnetwork(WilsonCowan(), name="slow", size=1, method="heun", dt=0.25)
        with pytest.raises(hwbs.RateError, match=r"dt of subnetwork 'slow' = 0\.25 ms"):
            hwbs.Network([_wc("fast", 1), slow]).configure()
