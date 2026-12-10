"""Validation of the spec objects: Subnetwork and Network construction, set_monitors."""

from fractions import Fraction

import numpy as np
import pytest

import hwbs
from hwbs import monitors
from hwbs.errors import ConfigurationError, PortError
from hwbs.models import Linear, WilsonCowan


def _wc(name="wc", **kwargs):
    kwargs = {"size": 2, "method": "heun", "dt": 0.1} | kwargs
    return hwbs.Subnetwork(WilsonCowan(), name=name, **kwargs)


class _Discrete(hwbs.DiscreteModel):
    state_vars = ("z",)
    input_ports = ("u",)
    output_ports = ("y",)
    param_spec = {}  # noqa: RUF012
    dt = 20.0

    def step(self, x, theta, u, key):
        return x

    def observe(self, x, theta):
        return x


class TestSubnetwork:
    def test_attributes(self):
        subnet = _wc(dt=0.1, parameters={"P": [0.5, 1.0]})
        assert subnet.name == "wc"
        assert subnet.size == 2
        assert subnet.method == "heun"
        assert subnet.dt == 0.1
        assert subnet._dt.denominator == 10  # held exactly
        np.testing.assert_array_equal(subnet.parameters["P"], [0.5, 1.0])
        assert subnet.parameters["tau_e"][0] == 10.0
        assert subnet.n_monitors == 0

    @pytest.mark.parametrize(
        ("kwargs", "match"),
        [
            ({"method": None}, "needs both method= and dt="),
            ({"dt": None}, "needs both method= and dt="),
            (
                {"method": "rk45"},
                r"unknown method 'rk45'; available are \['euler', 'euler_maruyama',",
            ),
            ({"dt": 0.0}, "dt of subnetwork 'wc' must be positive"),
            ({"size": 0}, "size must be a positive integer"),
            ({"size": 2.0}, "size must be a positive integer"),
            ({"size": True}, "size must be a positive integer"),
        ],
    )
    def test_rejects(self, kwargs, match):
        with pytest.raises(ConfigurationError, match=match):
            _wc(**kwargs)

    def test_rejects_empty_name(self):
        with pytest.raises(ConfigurationError, match="non-empty string"):
            _wc(name="")

    def test_accepts_numpy_size(self):
        assert _wc(size=np.int64(3)).size == 3

    def test_rejects_non_model(self):
        with pytest.raises(TypeError, match="must be a ContinuousModel or a DiscreteModel"):
            hwbs.Subnetwork(object(), name="x", size=1, method="euler", dt=1.0)  # type: ignore[arg-type]

    def test_discrete_model_brings_its_dt(self):
        subnet = hwbs.Subnetwork(_Discrete(), name="rnn", size=1)
        assert subnet.dt == 20.0
        assert subnet.method is None
        assert subnet.discrete
        assert repr(subnet) == "Subnetwork(_Discrete, name='rnn', size=1, dt=20.0)"
        # The same dt, however spelled, is no conflict.
        assert hwbs.Subnetwork(_Discrete(), name="rnn", size=1, dt=Fraction(20)).dt == 20.0

    @pytest.mark.parametrize(
        ("kwargs", "match"),
        [
            ({"dt": 10.0}, r"dt = 10.0 ms conflicts with the intrinsic dt = 20.0 ms"),
            (
                {"method": "euler"},
                "a discrete-time model is not integrated, so it takes no method=",
            ),
        ],
    )
    def test_discrete_model_rejects(self, kwargs, match):
        with pytest.raises(ConfigurationError, match=match):
            hwbs.Subnetwork(_Discrete(), name="rnn", size=1, **kwargs)


class TestSetMonitors:
    def test_two_monitors(self):
        subnet = _wc()
        subnet.set_monitors(monitors.Raw(["e", "i"]), monitors.Raw(["e", "i"], reduce_ports="mean"))
        assert subnet.n_monitors == 2
        assert subnet.monitors[0].n_channels == 2
        assert subnet.monitors[1].n_channels == 1

    def test_replaces(self):
        subnet = _wc()
        subnet.set_monitors(monitors.Raw("e"), monitors.Raw("i"))
        subnet.set_monitors(monitors.Raw("e"))
        assert subnet.n_monitors == 1

    def test_port_typo_raises_immediately(self):
        subnet = _wc()
        with pytest.raises(PortError, match=r"monitor 1 of subnetwork 'wc': \['E'\] not among"):
            subnet.set_monitors(monitors.Raw("e"), monitors.Raw(["E"]))
        assert subnet.n_monitors == 0  # nothing was set

    def test_rejects_non_monitor(self):
        with pytest.raises(TypeError, match="monitor 0 is a str"):
            _wc().set_monitors("e")  # type: ignore[arg-type]


class TestNetwork:
    def test_subnetwork_belongs_to_one_network(self):
        subnet = _wc()
        hwbs.Network([subnet])
        with pytest.raises(ConfigurationError, match="already belongs to another network"):
            hwbs.Network([subnet])

    def test_rejects_repeats_and_empty(self):
        subnet = _wc()
        with pytest.raises(ConfigurationError, match="listed more than once"):
            hwbs.Network([subnet, subnet])
        with pytest.raises(ConfigurationError, match="at least one"):
            hwbs.Network([])
        with pytest.raises(TypeError, match="expected Subnetwork"):
            hwbs.Network([WilsonCowan()])  # type: ignore[list-item]

    def test_names_unique_at_configure(self):
        net = hwbs.Network([_wc("a"), _wc("a")])
        with pytest.raises(
            ConfigurationError, match=r"unique .* repeated are 'a': subnetwork 'a', subnetwork 'a'"
        ):
            net.configure()

    def test_configure_without_T(self):
        net = hwbs.Network([_wc()])
        net.configure()
        with pytest.raises(ConfigurationError, match="warmup= is given without T="):
            net.configure(warmup=1.0)

    def test_configure_with_T_raises_early(self):
        net = hwbs.Network([_wc(dt=0.1)])
        net.configure(T=10.0, warmup=1.0)
        with pytest.raises(hwbs.RateError, match=r"T = 10\.05 ms"):
            net.configure(T=10.05)

    def test_model_shape_bug_is_reported_by_name(self):
        class Broken(Linear):
            def dfun(self, x, theta, u):
                return x[:1]

        net = hwbs.Network(
            [hwbs.Subnetwork(Broken(np.eye(2)), name="bad", size=1, method="euler", dt=1.0)]
        )
        with pytest.raises(ConfigurationError, match=r"'bad': Broken.dfun returns shape \(1,\)"):
            net.configure()


def test_version_is_the_one_in_pyproject():
    import tomllib
    from pathlib import Path

    pyproject = Path(__file__).parent.parent / "pyproject.toml"
    assert hwbs.__version__ == tomllib.loads(pyproject.read_text())["project"]["version"]
