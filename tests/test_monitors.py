"""Monitors: port reduction, and temporal averaging against offline averages of a raw record."""

import numpy as np
import pytest

import hwbs
from hwbs import monitors
from hwbs.errors import ConfigurationError, RateError
from hwbs.models import Linear
from hwbs.monitors import select

PORTS = ("a", "b", "c")
A = np.array([[-0.2, 1.0, 0.0], [-1.0, -0.2, 0.5], [0.0, -0.5, -0.3]])
X0 = np.arange(12.0).reshape(4, 3) / 10


def _network(*mons, raw=True):
    """A 3-port linear subnetwork of 4 nodes at dt = 0.1, with a raw monitor first."""
    subnet = hwbs.Subnetwork(
        Linear(A, state_vars=PORTS),
        name="lin",
        size=4,
        parameters={"gamma": [0.0, -0.1, -0.2, -0.3]},
        method="heun",
        dt=0.1,
    )
    subnet.set_monitors(*((monitors.Raw(list(PORTS)),) if raw else ()), *mons)
    return hwbs.Network([subnet])


def _simulate(*mons, T=2.0, **kwargs):
    return _network(*mons).simulate(init={"lin": X0}, T=T, **kwargs)["lin"]


def _record(*mons):
    """Every monitor's data."""
    return [np.asarray(s.data) for s in _simulate(*mons)]


def offline(raw, before, n_dt, n_window):
    """Average of a raw record, window by window: the sample completing at step c (from 1)
    averages samples c - n_window + 1 .. c. `before` holds the samples preceding the record,
    oldest first, at least n_window of them."""
    extended = np.concatenate([before[-n_window:], raw])
    return np.stack([extended[c : c + n_window].mean(0) for c in range(n_dt, len(raw) + 1, n_dt)])


def test_none_is_an_exact_selection():
    full, picked = _record(monitors.Raw(["c", "a"]))
    assert picked.shape == (20, 4, 2)
    np.testing.assert_array_equal(picked, full[:, :, [2, 0]])


@pytest.mark.parametrize(
    ("reduce_ports", "coefficients"),
    [("sum", [1.0, 1.0]), ("mean", [0.5, 0.5]), ([2.0, -0.5], [2.0, -0.5])],
    ids=["sum", "mean", "weighted"],
)
def test_reductions_match_offline(reduce_ports, coefficients):
    full, reduced = _record(monitors.Raw(["b", "c"], reduce_ports=reduce_ports))
    assert reduced.shape == (20, 4, 1)
    expected = full[:, :, 1:] @ np.asarray(coefficients)
    np.testing.assert_allclose(reduced[:, :, 0], expected, rtol=1e-6, atol=1e-7)


class TestSelection:
    def test_resolve(self):
        sel = select.resolve(("c", "a"), "mean", PORTS, "m")
        assert sel.indices == (2, 0)
        assert sel.coefficients == (0.5, 0.5)
        assert sel.n_channels == 1
        assert select.resolve(("b",), "none", PORTS, "m").n_channels == 1

    @pytest.mark.parametrize(
        ("ports", "reduce_ports", "match"),
        [
            ([], "none", "at least one port"),
            (["a", "a"], "none", r"\['a'\] named more than once"),
            (["a", "b"], "max", "reduce_ports must be 'none', 'sum', 'mean'"),
            (["a", "b"], [1.0], r"1 coefficient\(s\) for 2 port\(s\)"),
            ([1], "none", "port names must be strings"),
        ],
    )
    def test_rejects(self, ports, reduce_ports, match):
        with pytest.raises(ConfigurationError, match=match):
            monitors.Raw(ports, reduce_ports=reduce_ports)

    def test_single_port_spelling(self):
        mon = monitors.Raw("e")
        assert mon.ports == ("e",)
        assert mon.n_channels == 1


class TestKinds:
    """Each kind is its own class on the one base, differing only in its defaults."""

    def test_defaults(self):
        raw = monitors.Raw("a")
        sub = monitors.Subsample("a", dt=0.5)
        avg = monitors.TemporalAverage("a", dt=0.5)
        assert (raw.dt, raw.window) == (None, None)
        assert (sub.dt, sub.window) == (0.5, None)
        assert (avg.dt, avg.window) == (0.5, 0.5)

    def test_names(self):
        for kind in (monitors.Raw("a"), monitors.Subsample("a", dt=0.5)):
            assert isinstance(kind, monitors.Monitor)
            assert not isinstance(kind, monitors.TemporalAverage)
            assert repr(kind).startswith(type(kind).__name__ + "(")

    def test_base_is_not_a_monitor_of_its_own(self):
        with pytest.raises(TypeError, match="base class"):
            monitors.Monitor("a", dt=0.5)

    def test_set_monitors_rejects_other_objects(self):
        with pytest.raises(TypeError, match="monitor 0 is a str"):
            _network("a", raw=False)


class TestTemporalAverage:
    @pytest.mark.parametrize(
        ("dt", "window", "align", "n_ahead"),
        [
            (0.5, None, "causal", 0),  # tiles the run: accumulates, no ring
            (0.5, 1.0, "causal", 0),  # overlapping windows, reaching before t = 0
            (0.5, 0.2, "causal", 0),  # gaps between windows
            (0.1, 0.3, "causal", 0),  # a window completes every step
            (0.5, 1.0, "center", 4),  # an even window: centred half a step into the past
            (0.5, 0.5, "center", 2),  # an odd one: symmetric
            (0.4, 1.1, 0.3, 3),  # an explicit lookahead, off the monitor's own grid
        ],
    )
    def test_equals_offline_average(self, dt, window, align, n_ahead, rtol):
        """Before t = 0 the system rested at its initial state, so a window reaching back
        averages the initial observable there. The labels are the window's reference point,
        which is what catches a sample labelled at its window's end."""
        raw, averaged = _simulate(monitors.TemporalAverage(list(PORTS), dt, window, align))
        n_dt = round(dt / 0.1)
        n_window = round((window or dt) / 0.1)
        before = np.broadcast_to(X0, (n_window, *X0.shape))
        expected = offline(np.asarray(raw.data), before, n_dt, n_window)
        np.testing.assert_allclose(averaged.data, expected, rtol=rtol)

        completes = np.arange(1, len(expected) + 1) * n_dt
        np.testing.assert_allclose(averaged.time, (completes - n_ahead) * 0.1, rtol=1e-15)
        assert averaged.data.shape == (round(2.0 / dt), 4, 3)

    def test_reduces_ports_first(self, rtol):
        raw, averaged = _simulate(
            monitors.TemporalAverage(["a", "c"], dt=0.5, window=1.0, reduce_ports=[1.0, -2.0])
        )
        reduced = np.asarray(raw.data)[..., [0]] - 2 * np.asarray(raw.data)[..., [2]]
        before = np.broadcast_to(X0[:, [0]] - 2 * X0[:, [2]], (10, 4, 1))
        np.testing.assert_allclose(averaged.data, offline(reduced, before, 5, 10), rtol=rtol)

    def test_subsample_is_every_nth_raw_sample(self):
        raw, sub = _simulate(monitors.Subsample(list(PORTS), dt=0.5))
        np.testing.assert_array_equal(sub.data, np.asarray(raw.data)[4::5])
        np.testing.assert_array_equal(sub.time, raw.time[4::5])

    def test_windows_before_zero_see_the_warmup(self, rtol):
        """After a warm-up, a window reaching before t = 0 averages the warm-up's samples, not
        the initial state: the monitor kept running through it. The warm-up need not be a
        multiple of the monitor's dt."""
        long = _network(raw=True).simulate(init={"lin": X0}, T=2.3)["lin"][0]
        mon = monitors.TemporalAverage(list(PORTS), dt=0.5, window=1.2, align="center")
        warmed = _network(mon, raw=False).simulate(init={"lin": X0}, T=2.0, warmup=0.3)["lin"][0]
        samples = np.asarray(long.data)
        before = np.concatenate([np.broadcast_to(X0, (12, *X0.shape)), samples[:3]])
        np.testing.assert_allclose(warmed.data, offline(samples[3:], before, 5, 12), rtol=rtol)


class TestTemporalAverageContinuation:
    """Bitwise, like every continuation: a monitor's ring is part of the state."""

    MON = staticmethod(
        lambda: monitors.TemporalAverage(list(PORTS), dt=0.5, window=1.2, align="center")
    )

    def test_labels_tile_chained_runs(self):
        net = _network(self.MON())
        long = net.simulate(init={"lin": X0}, T=4.0)["lin"]
        first = net.simulate(init={"lin": X0}, T=2.0)
        second = net.simulate(state=first.final_state, T=2.0)["lin"]
        for a, b, c in zip(long, first["lin"], second, strict=True):
            np.testing.assert_array_equal(a.data, np.concatenate([b.data, c.data]))
            # Labels are relative to each run's start: shifted by T, they continue the first
            # run's with no gap and no overlap.
            np.testing.assert_allclose(a.time, np.concatenate([b.time, c.time + 2.0]), rtol=1e-15)

    def test_warmup_is_a_discarded_run(self):
        net = _network(self.MON())
        warmed = net.simulate(init={"lin": X0}, T=2.0, warmup=1.5)["lin"]
        discarded = net.simulate(init={"lin": X0}, T=1.5)
        after = net.simulate(state=discarded.final_state, T=2.0)["lin"]
        for a, b in zip(warmed, after, strict=True):
            np.testing.assert_array_equal(a.data, b.data)


class TestTiming:
    @pytest.mark.parametrize(
        ("mon", "match"),
        [
            (
                monitors.TemporalAverage("a", dt=0.25),
                r"dt of monitor 0 of subnetwork 'lin' = 0\.25 ms is not an integer multiple of "
                r"the subnetwork dt = 0\.1 ms",
            ),
            (monitors.TemporalAverage("a", dt=0.5, window=0.15), r"window of monitor 0 .* 0\.15"),
            (monitors.TemporalAverage("a", dt=0.5, align=0.05), r"align of monitor 0 .* 0\.05"),
            (
                monitors.TemporalAverage("a", dt=0.5, align=0.6),
                r"= 0\.6 ms looks further ahead than its window = 0\.5 ms",
            ),
        ],
    )
    def test_rejected_at_set_monitors(self, mon, match):
        with pytest.raises(RateError, match=match):
            _network(mon, raw=False)

    def test_run_length_must_be_a_multiple_of_every_monitor_dt(self):
        net = _network(monitors.TemporalAverage("a", dt=0.5))
        with pytest.raises(RateError, match=r"T = 2\.2 ms .* dt of monitor 1 of subnetwork 'lin'"):
            net.simulate(init={"lin": X0}, T=2.2)

    def test_align_spelling(self):
        with pytest.raises(ConfigurationError, match="align must be 'causal', 'center'"):
            monitors.TemporalAverage("a", dt=0.5, align="centre")  # type: ignore[arg-type]
