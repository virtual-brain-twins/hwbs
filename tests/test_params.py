import numpy as np
import pytest

import hwbs
from hwbs import ParameterRangeWarning
from hwbs.errors import ConfigurationError
from hwbs.models import ParamSpec, WilsonCowan
from hwbs.models.params import resolve_parameters

SPEC = {
    "a": ParamSpec(default=1.0),
    "b": ParamSpec(),  # required
}


def test_scalar_broadcasts_and_default_fills():
    values = resolve_parameters(SPEC, {"b": 2.0}, 3, "here")
    np.testing.assert_array_equal(values["a"], [1.0, 1.0, 1.0])
    np.testing.assert_array_equal(values["b"], [2.0, 2.0, 2.0])
    assert values["a"].dtype == np.float64


def test_per_node_array_is_copied_and_read_only():
    given = np.array([1.0, 2.0, 3.0])
    values = resolve_parameters(SPEC, {"b": given}, 3, "here")
    given[0] = 99.0
    np.testing.assert_array_equal(values["b"], [1.0, 2.0, 3.0])
    with pytest.raises(ValueError, match="read-only"):
        values["b"][0] = 0.0


@pytest.mark.parametrize("shape", [(2,), (3, 1), (1, 3)])
def test_rejects_wrong_shape(shape):
    with pytest.raises(ConfigurationError, match=r"here: parameter 'b' has shape .* \(3,\)"):
        resolve_parameters(SPEC, {"b": np.zeros(shape)}, 3, "here")


def test_rejects_unknown_name():
    with pytest.raises(ConfigurationError, match=r"unknown parameter\(s\) \['c'\]"):
        resolve_parameters(SPEC, {"b": 1.0, "c": 1.0}, 3, "here")


def test_rejects_missing_required():
    with pytest.raises(ConfigurationError, match=r"required parameter\(s\) \['b'\] not given"):
        resolve_parameters(SPEC, {}, 3, "here")


def test_subnetwork_resolves_eagerly():
    with pytest.raises(ConfigurationError, match="subnetwork 'wc': unknown parameter"):
        hwbs.Subnetwork(
            WilsonCowan(), name="wc", size=2, parameters={"tau": 1.0}, method="euler", dt=0.1
        )


def test_out_of_range_warns_at_configure_naming_the_nodes():
    tau = np.array([10.0, -1.0, 10.0, -2.0])
    subnet = hwbs.Subnetwork(
        WilsonCowan(), name="wc", size=4, parameters={"tau_e": tau}, method="euler", dt=0.1
    )
    net = hwbs.Network([subnet])
    with pytest.warns(ParameterRangeWarning, match=r"'wc': parameter 'tau_e' .* \[1, 3\]"):
        net.configure()
