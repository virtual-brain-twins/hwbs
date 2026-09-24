import numpy as np
import pytest

import hwbs
from hwbs import monitors
from hwbs.errors import ConfigurationError
from hwbs.models import Linear
from hwbs.monitors import select

PORTS = ("a", "b", "c")


def _record(*mons):
    """Simulate a 3-port linear subnetwork and return every monitor's data."""
    A = np.array([[-0.2, 1.0, 0.0], [-1.0, -0.2, 0.5], [0.0, -0.5, -0.3]])
    subnet = hwbs.Subnetwork(
        Linear(A, state_vars=PORTS),
        name="lin",
        size=4,
        parameters={"gamma": [0.0, -0.1, -0.2, -0.3]},
        method="heun",
        dt=0.1,
    )
    subnet.set_monitors(monitors.Raw(list(PORTS)), *mons)
    x0 = np.arange(12.0).reshape(4, 3) / 10
    res = hwbs.Network([subnet]).simulate(init={"lin": x0}, T=2.0)
    return [np.asarray(s.data) for s in res["lin"]]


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
