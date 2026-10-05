"""Connectivity in isolation: tick conversion, floor offsets, the gather, the Connection spec."""

import math
from dataclasses import dataclass
from fractions import Fraction

import jax.numpy as jnp
import numpy as np
import pytest
import scipy.sparse

import hwbs
from hwbs.connectivity import bridge, delays, history
from hwbs.connectivity.select import PortSelection
from hwbs.errors import ConfigurationError, PortError
from hwbs.models import Linear, WilsonCowan


class TestTicks:
    @pytest.mark.parametrize(
        ("dt_base", "delay", "ticks"),
        [("0.1", 5.0, 50), ("0.01", 0.07, 7), ("0.01", 0.29, 29), ("0.3", 0.9, 3), ("1", 0.0, 0)],
    )
    def test_decimal_delays_land_on_the_grid(self, dt_base, delay, ticks):
        """The naive product misses: 0.07 * 100 is 7.000000000000001, one tick too many for
        any bridge that rounds up."""
        assert delays.to_ticks(np.array(delay), Fraction(dt_base)) == ticks

    def test_off_grid_delays_stay_off_it(self):
        np.testing.assert_array_equal(
            delays.to_ticks(np.array([0.25, 1.05, 3.3333]), Fraction("0.1")),
            [2.5, 10.5, 33.333],
        )

    @pytest.mark.parametrize(
        "dtype", [jnp.float32, pytest.param(jnp.float64, marks=pytest.mark.x64)]
    )
    def test_traced_snap_matches_host_rule(self, dtype):
        """lengths / velocity, formed in the prologue at the working precision."""
        lengths = np.array([float(str(k / 10)) for k in range(1, 3001)])
        ticks = delays.snap(jnp.asarray(lengths, dtype) / dtype(3.0) * 10)
        exact = [Fraction(str(v)) / 3 * 10 for v in lengths]
        on_grid = np.array([e.denominator == 1 for e in exact])
        np.testing.assert_array_equal(
            np.asarray(ticks)[on_grid], [int(e) for e, g in zip(exact, on_grid, strict=True) if g]
        )

    def test_horizon(self):
        # ceil(max_delay / Delta) back, one look-ahead entry, one of margin
        assert delays.horizon(50.0, 1) == 52
        assert delays.horizon(50.0, 4) == 13 + 2
        assert delays.horizon(0.0, 1) == 2


class TestFloorOffsets:
    @pytest.mark.parametrize("m", [1, 2, 3, 5])
    def test_against_counting(self, m):
        """The offset from the newest sample equals newest - floor((n - tau) / m), counted
        directly on absolute ticks, at every phase and for every kind of delay."""
        taus = np.array([0.0, 0.5, 1.0, 2.0, 2.5, 3.0, 4.75, 7.0, 10.0, 11.0])
        for r in range(m):
            got = np.asarray(bridge.floor_offsets(jnp.asarray(taus), m, r))
            for a in (0, 3, 17):
                n = a * m + r
                newest = math.ceil(n / m)
                expected = [newest - math.floor((n - tau) / m) for tau in taus]
                np.testing.assert_array_equal(got, expected)

    def test_zero_delay_reads_the_current_sample(self):
        assert int(bridge.floor_offsets(jnp.zeros(()), 1, 0)) == 0


class TestHistory:
    def test_newest_sample_is_ahead_for_a_slow_source(self):
        ticks = jnp.arange(9)
        np.testing.assert_array_equal(history.newest_sample(ticks, 4), [0, 1, 1, 1, 1, 2, 2, 2, 2])

    def test_write_is_addressed_by_absolute_sample(self):
        buffer = jnp.zeros((5, 1, 1))
        buffer = history.write(buffer, jnp.asarray(12), jnp.ones((1, 1)))
        assert float(buffer[12 % 5, 0, 0]) == 1.0
        assert float(buffer.sum()) == 1.0

    def test_gather_against_numpy(self, rng):
        horizon, n_src, n_tgt, d_o = 7, 4, 3, 2
        buffer = rng.normal(size=(horizon, n_src, d_o))
        offsets = rng.integers(0, horizon - 1, size=(n_tgt, n_src))
        newest = 23
        selection = PortSelection((1, 0), (2.0, -0.5))
        got = history.gather(
            jnp.asarray(buffer), jnp.asarray(newest), jnp.asarray(offsets), selection
        )
        slots = (newest - offsets) % horizon
        cols = np.arange(n_src)[None, :]
        expected = 2.0 * buffer[slots, cols, 1] - 0.5 * buffer[slots, cols, 0]
        np.testing.assert_allclose(got, expected, rtol=1e-6)

    def test_scalar_offset_broadcasts_over_sources(self, rng):
        buffer = jnp.asarray(rng.normal(size=(3, 4, 1)))
        got = history.gather(buffer, jnp.asarray(5), jnp.asarray(0), PortSelection((0,), (1.0,)))
        np.testing.assert_array_equal(got, buffer[5 % 3, :, 0])


@dataclass(frozen=True)
class Difference:
    needs_target = True

    def pre(self, src, tgt):
        return src - tgt


def _linear(size=3, **kwargs):
    return hwbs.Subnetwork(
        Linear(np.array([[-1.0, 0.5], [0.0, -1.0]]), state_vars=["v", "w"]),
        name="lin",
        size=size,
        method="euler",
        dt=0.1,
        **kwargs,
    )


class TestConnectionSpec:
    def test_recorded_on_the_subnetwork(self):
        subnet = _linear()
        subnet.add_intra_connections(weights=np.eye(3), source="v", target="w")
        subnet.add_intra_connections(
            weights=np.eye(3), source=["v", "w"], target="v", reduce_ports="mean"
        )
        first, second = subnet.connections
        assert first.selection == PortSelection((0,), (1.0,))
        assert second.selection == PortSelection((0, 1), (0.5, 0.5))
        assert first.max_delay == 0.0
        assert "intra-connection 1 of subnetwork 'lin'" in second.label

    @pytest.mark.parametrize(
        ("kwargs", "error", "match"),
        [
            ({"source": "x"}, PortError, r"source: \['x'\] not among the output ports"),
            ({"target": "x"}, PortError, r"target 'x' not among the input ports"),
            ({"source": ["v", "w"]}, ConfigurationError, "so reduce_ports= is required"),
            ({"reduce_ports": "none"}, ConfigurationError, "must be 'sum', 'mean' or a sequence"),
            ({"weights": np.eye(2)}, ConfigurationError, r"weights has shape \(2, 2\); expected"),
            ({"weights": np.full((3, 3), np.nan)}, ConfigurationError, "weights must be finite"),
            ({"delays": -np.eye(3)}, ConfigurationError, "delays must be non-negative"),
            ({"delays": np.eye(3), "lengths": np.eye(3)}, ConfigurationError, "not both"),
            ({"lengths": np.eye(3)}, ConfigurationError, "lengths= and velocity= go together"),
            ({"velocity": 3.0}, ConfigurationError, "lengths= and velocity= go together"),
            ({"lengths": np.eye(3), "velocity": 0.0}, ConfigurationError, "velocity must be a pos"),
            ({"max_delay": 1.0}, ConfigurationError, "max_delay= is given without delays"),
            ({"delays": np.eye(3), "min_velocity": 1.0}, ConfigurationError, "min_velocity= goes"),
            (
                {"delays": 2 * np.eye(3), "max_delay": 1.5},
                ConfigurationError,
                r"a delay of 2\.0 ms exceeds max_delay = 1\.5 ms",
            ),
            (
                {"lengths": 6 * np.eye(3), "velocity": 2.0, "max_delay": 2.0},
                ConfigurationError,
                r"gives delays up to 3\.0 ms, beyond max_delay = 2\.0 ms",
            ),
            (
                {"lengths": np.eye(3), "velocity": 0.5, "min_velocity": 1.0},
                ConfigurationError,
                "below min_velocity",
            ),
            ({"coupling": Difference()}, ConfigurationError, "ref_port= must name one"),
            ({"ref_port": "v"}, ConfigurationError, "Direct does not"),
            ({"coupling": Difference(), "ref_port": "z"}, PortError, r"ref_port: \['z'\]"),
            ({"bridge": "cubic"}, ConfigurationError, "unknown bridge 'cubic'"),
            ({"window": 1.0}, ConfigurationError, "window= applies only to bridge='mean'"),
            (
                {"bridge": "mean", "window": 0.0},
                ConfigurationError,
                r"intra-connection 0 of subnetwork 'lin': window must be positive",
            ),
            ({"coupling": "direct"}, TypeError, "must be a Coupling"),
        ],
    )
    def test_rejects(self, kwargs, error, match):
        kwargs = {"weights": np.eye(3), "source": "v", "target": "w"} | kwargs
        subnet = _linear()
        with pytest.raises(error, match=match):
            subnet.add_intra_connections(**kwargs)
        assert subnet.connections == ()

    @pytest.mark.parametrize(
        ("kwargs", "match"),
        [
            ({"max_nnz": 10}, "sparse connectivity is not supported yet"),
            ({"weights": scipy.sparse.eye(3, format="csr")}, "sparse weights are not supported"),
        ],
    )
    def test_later_stages(self, kwargs, match):
        kwargs = {"weights": np.eye(3), "source": "v", "target": "w"} | kwargs
        with pytest.raises(NotImplementedError, match=match):
            _linear().add_intra_connections(**kwargs)

    def test_max_delay_defaults_to_the_longest(self):
        subnet = _linear()
        subnet.add_intra_connections(
            weights=np.eye(3), source="v", target="w", delays=2 * np.eye(3)
        )
        subnet.add_intra_connections(
            weights=np.eye(3), source="v", target="w", lengths=6 * np.eye(3), velocity=2.0
        )
        subnet.add_intra_connections(
            weights=np.eye(3),
            source="v",
            target="w",
            lengths=6 * np.eye(3),
            velocity=2.0,
            min_velocity=1.5,
        )
        assert [c.max_delay for c in subnet.connections] == [2.0, 3.0, 4.0]

    def test_bumps_the_revision(self):
        subnet = _linear()
        before = subnet._revision
        subnet.add_intra_connections(weights=np.eye(3), source="v", target="w")
        subnet.set_post("w", "tanh")
        assert subnet._revision == before + 2


class TestPost:
    def test_names_and_functions(self):
        subnet = hwbs.Subnetwork(WilsonCowan(), name="wc", size=2, method="euler", dt=0.1)
        subnet.set_post("e", "tanh")
        fn = lambda s: 2 * s  # noqa: E731
        subnet.set_post("i", fn)
        assert subnet.posts["e"] is jnp.tanh
        assert subnet.posts["i"] is fn
        subnet.set_post("e", "identity")
        assert subnet.posts["e"] is None

    @pytest.mark.parametrize(
        ("port", "post", "error", "match"),
        [
            ("x", "tanh", PortError, r"'x' not among the input ports \['e', 'i'\]"),
            ("e", "softsign", ConfigurationError, r"unknown post-synaptic .* 'softsign'"),
            ("e", 3.0, TypeError, "must be a name or a function"),
        ],
    )
    def test_rejects(self, port, post, error, match):
        subnet = hwbs.Subnetwork(WilsonCowan(), name="wc", size=2, method="euler", dt=0.1)
        with pytest.raises(error, match=match):
            subnet.set_post(port, post)
