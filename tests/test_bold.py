"""The BOLD monitor: Balloon-Windkessel haemodynamics against an independent solution, its
response to a brief pulse, and its state carried through chained runs and warm-up."""

from fractions import Fraction

import numpy as np
import pytest

import hwbs
from hwbs import monitors
from hwbs.errors import ConfigurationError, RateError
from hwbs.models import Linear
from hwbs.monitors.bold import MAX_SUBSTEP, Bold
from reference import LinearMap, balloon_windkessel


def _discrete(dt, size=2, a=0.9, c=0.05):
    """A noisy AR(1) at the given dt: a signal of modest amplitude and no particular shape."""
    subnet = hwbs.Subnetwork(
        LinearMap(dt=dt, stochastic=c > 0), name="m", size=size, parameters={"a": a, "c": c}
    )
    return subnet


class TestHaemodynamics:
    @pytest.mark.x64
    @pytest.mark.parametrize(
        ("dt", "n_substeps", "n_steps"),
        [(100.0, 10, 200), (5.0, 1, 2000)],
        ids=["substepped", "one-step"],
    )
    def test_against_reference_solution(self, dt, n_substeps, n_steps):
        """Driven by what a raw monitor records, sample for sample, the BOLD signal is the
        reference's, integrated to tight tolerance in the original variables -- which pins the
        equations, the alignment of the held input with its step, and the substepping."""
        subnet = _discrete(dt)
        subnet.set_monitors(monitors.Raw("x"), monitors.Bold("x", dt=dt))
        assert Bold("x", dt=dt)._transform(Fraction(str(dt))).n_substeps == n_substeps
        res = hwbs.Network([subnet]).simulate(init={"m": [[0.0], [0.3]]}, T=n_steps * dt)
        raw, bold = (np.asarray(s.data) for s in res["m"])
        expected = balloon_windkessel(raw, dt)
        assert np.abs(expected).max() > 1e-4  # a real response, not two zeros agreeing
        np.testing.assert_allclose(bold, expected, rtol=0, atol=1e-6 * np.abs(expected).max())

    def test_average_is_over_the_signal(self, rtol):
        """The temporal average comes after the haemodynamics, and a window reaching before
        t = 0 averages the signal at rest there -- zero, not the initial observable."""
        subnet = _discrete(20.0, a=0.95)
        subnet.set_monitors(monitors.Bold("x", dt=20.0), monitors.Bold("x", dt=80.0, window=160.0))
        res = hwbs.Network([subnet]).simulate(init={"m": [[1.0], [0.5]]}, T=4000.0)
        every, averaged = (np.asarray(s.data) for s in res["m"])
        padded = np.concatenate([np.zeros((4, *every.shape[1:])), every])
        # Sample s (from 1) is padded[s + 3]; the window completing at s holds s - 7 .. s.
        expected = np.stack([padded[s - 4 : s + 4].mean(0) for s in range(4, len(every) + 1, 4)])
        np.testing.assert_allclose(averaged, expected, rtol=100 * rtol)

    def test_rest_is_silent(self):
        subnet = _discrete(20.0, c=0.0)
        subnet.set_monitors(monitors.Bold("x", dt=100.0))
        res = hwbs.Network([subnet]).simulate(init={"m": "zeros"}, T=1000.0)
        np.testing.assert_array_equal(res["m"][0].data, 0.0)

    def test_response_to_a_brief_pulse(self):
        """The canonical shape: a peak a few seconds after a brief burst of activity (some 3 s
        with these constants), an undershoot after it, and a return towards rest."""
        subnet = hwbs.Subnetwork(
            Linear([[-0.01]]), name="m", size=1, parameters={"gamma": 0.0}, method="heun", dt=1.0
        )
        subnet.set_monitors(monitors.Bold("x", dt=100.0))
        res = hwbs.Network([subnet]).simulate(init={"m": [[1.0]]}, T=40000.0)
        time, bold = res["m"][0].time, np.asarray(res["m"][0].data[:, 0, 0])
        peak = int(np.argmax(bold))
        assert 2500.0 <= time[peak] <= 6000.0
        assert bold[peak] > 0
        assert bold[peak:].min() < -0.05 * bold[peak]  # undershoot
        assert abs(bold[-1]) < 0.01 * bold[peak]

    def test_channels_are_separate(self, rtol):
        """Each channel drives haemodynamics of its own; reducing first drives one.

        To round-off: two channels and one are compiled to different code, and XLA on CPU may
        fuse a multiply and an add into one FMA in one and not in the other.
        """
        subnet = hwbs.Subnetwork(
            Linear([[-0.01, 0.0], [0.0, -0.02]], state_vars=["a", "b"]),
            name="m",
            size=2,
            parameters={"gamma": 0.0},
            method="heun",
            dt=10.0,
        )
        subnet.set_monitors(
            monitors.Bold(["a", "b"], dt=100.0),
            monitors.Bold("a", dt=100.0),
            monitors.Bold("b", dt=100.0),
            monitors.Bold(["a", "b"], dt=100.0, reduce_ports="mean"),
            monitors.Bold(["a", "b"], dt=100.0, reduce_ports="none", window=10.0),
        )
        res = hwbs.Network([subnet]).simulate(init={"m": [[1.0, 0.5], [0.0, 2.0]]}, T=5000.0)
        both, a, b, mean, last = (np.asarray(s.data) for s in res["m"])
        assert both.shape == (50, 2, 2)
        np.testing.assert_allclose(both[..., :1], a, rtol=10 * rtol)
        np.testing.assert_allclose(both[..., 1:], b, rtol=10 * rtol)
        assert mean.shape == (50, 2, 1)
        assert not np.allclose(mean[..., 0], 0.5 * (a + b)[..., 0], rtol=1e-3)  # nonlinear
        assert last.shape == (50, 2, 2)


class TestState:
    """Bitwise: the haemodynamic state is state, carried as the history and the rings are."""

    def _network(self):
        subnet = _discrete(20.0, size=3, a=0.95, c=0.1)
        subnet.set_monitors(
            monitors.Bold("x", dt=200.0),  # accumulates
            monitors.Bold("x", dt=200.0, window=600.0, align="center"),  # keeps a ring
        )
        return hwbs.Network([subnet])

    def test_chained_runs_equal_one_long_run(self):
        net = self._network()
        init = {"m": [[0.1], [0.0], [-0.1]]}
        long = net.simulate(init=init, T=4000.0, key=3)
        first = net.simulate(init=init, T=2000.0, key=3)
        second = net.simulate(state=first.final_state, T=2000.0)
        for k in range(2):
            np.testing.assert_array_equal(
                long["m"][k].data, np.concatenate([first["m"][k].data, second["m"][k].data])
            )

    def test_warmup_carries_the_haemodynamics(self):
        """Warm-up discards output, not monitor state: BOLD arrives at t = 0 past its own
        transient."""
        net = self._network()
        init = {"m": [[0.1], [0.0], [-0.1]]}
        warmed = net.simulate(init=init, T=2000.0, warmup=4000.0, key=3)
        discarded = net.simulate(init=init, T=4000.0, key=3)
        after = net.simulate(state=discarded.final_state, T=2000.0)
        cold = net.simulate(init=init, T=2000.0, key=3)
        for k in range(2):
            np.testing.assert_array_equal(warmed["m"][k].data, after["m"][k].data)
            assert not np.allclose(warmed["m"][k].data, cold["m"][k].data)

    def test_state_from_a_network_without_bold(self):
        subnet = _discrete(20.0, size=3)
        subnet.set_monitors(
            monitors.TemporalAverage("x", dt=200.0),
            monitors.TemporalAverage("x", dt=200.0, window=600.0, align="center"),
        )
        res = hwbs.Network([subnet]).simulate(init={"m": "zeros"}, T=200.0)
        with pytest.raises(ConfigurationError, match="a transform state for monitor 0"):
            self._network().simulate(state=res.final_state, T=200.0)


class TestSpec:
    def test_substeps(self):
        assert MAX_SUBSTEP == 10
        assert Bold("x", dt=100.0)._transform(Fraction(20)).n_substeps == 2
        assert Bold("x", dt=100.0)._transform(Fraction(20)).substep == 10.0
        assert Bold("x", dt=100.0)._transform(Fraction(25)).substep == 25.0 / 3
        assert Bold("x", dt=100.0)._transform(Fraction(1, 10)).n_substeps == 1

    def test_defaults(self):
        bold = Bold(["a", "b"], dt=2000.0, reduce_ports="mean")
        assert bold.window == 2000.0
        assert bold.n_channels == 1
        assert (bold.k1, bold.k2, bold.k3) == pytest.approx((2.38, 2.0, 0.48))
        assert isinstance(bold, monitors.Monitor)
        assert not isinstance(bold, monitors.TemporalAverage)

    @pytest.mark.parametrize(
        ("kwargs", "match"),
        [
            ({"kappa": 0.0}, "kappa must be positive"),
            ({"tau": -1.0}, "tau must be positive"),
            ({"rho": 1.0}, "rho is an extraction fraction below 1"),
            ({"efficacy": float("nan")}, "efficacy must be a finite number"),
            ({"k2": "2"}, "k2 must be a finite number"),
        ],
    )
    def test_rejects(self, kwargs, match):
        with pytest.raises(ConfigurationError, match=match):
            Bold("x", dt=100.0, **kwargs)

    def test_timing_is_checked_at_set_monitors(self):
        subnet = _discrete(20.0)
        with pytest.raises(RateError, match="dt of monitor 0"):
            subnet.set_monitors(monitors.Bold("x", dt=30.0))
