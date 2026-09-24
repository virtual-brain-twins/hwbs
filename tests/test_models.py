import jax.numpy as jnp
import numpy as np
import pytest

from hwbs.errors import ConfigurationError
from hwbs.models import ContinuousModel, DiscreteModel, Linear, ParamSpec, WilsonCowan
from hwbs.models.base import validate_model


def _theta(model):
    return {k: jnp.asarray(v.default) for k, v in model.param_spec.items()}


class _Minimal(ContinuousModel):
    state_vars = ("a", "b")
    input_ports = ("a", "drive")
    output_ports = ("a",)
    param_spec = {}  # noqa: RUF012
    additive_ports = {"a": "a", "drive": "b"}  # noqa: RUF012

    def dfun(self, x, theta, u):
        return -x

    def observe(self, x, theta):
        return x[:1]


class TestDeclarations:
    @pytest.mark.parametrize("model", [WilsonCowan(), Linear(), Linear(np.eye(3))])
    def test_library_models_are_consistent(self, model):
        validate_model(model)
        assert isinstance(model, ContinuousModel)
        assert not isinstance(model, DiscreteModel)

    def test_counts(self):
        wc = WilsonCowan()
        assert (wc.n_state, wc.n_input_ports, wc.n_output_ports) == (2, 2, 2)
        model = _Minimal()
        assert (model.n_state, model.n_input_ports, model.n_output_ports) == (2, 2, 1)

    def test_usage_sketch_ports(self):
        wc = WilsonCowan()
        assert wc.input_ports == ("e", "i")
        assert wc.output_ports == ("e", "i")
        # The sketch names port 'e' as a handle for state noise, so it must be additive.
        assert wc.additive_ports["e"] == "e"

    def test_param_spec_defaults(self):
        spec = ParamSpec()
        assert spec.default is None
        assert spec.range == (-np.inf, np.inf)


class TestValidation:
    def _variant(self, **attrs):
        model = _Minimal()
        for name, value in attrs.items():
            setattr(model, name, value)
        return model

    def test_minimal_is_valid(self):
        validate_model(_Minimal())

    @pytest.mark.parametrize(
        ("attrs", "match"),
        [
            ({"state_vars": ()}, "no state variables"),
            ({"input_ports": ("a", "a")}, r"repeats input_ports \['a'\]"),
            ({"additive_ports": {"x": "a"}}, "additive port 'x' is not one of its input ports"),
            ({"additive_ports": {"drive": "z"}}, "feeds 'z', which is not one of its state"),
            ({"additive_ports": {"a": "b"}}, "noise handle by that name would be ambiguous"),
            ({"param_spec": {"k": 1.0}}, r"param_spec\['k'\] is not a ParamSpec"),
        ],
    )
    def test_rejects(self, attrs, match):
        with pytest.raises(ConfigurationError, match=match):
            validate_model(self._variant(**attrs))

    def test_missing_declaration(self):
        class Bare:
            state_vars = ("x",)

        with pytest.raises(ConfigurationError, match="does not declare input_ports"):
            validate_model(Bare())  # type: ignore[arg-type]


class TestLinear:
    def test_default_is_one_dimensional(self):
        model = Linear()
        assert model.state_vars == ("x",)
        np.testing.assert_array_equal(model.A, [[-1.0]])

    def test_names(self):
        assert Linear(np.eye(2)).state_vars == ("x0", "x1")
        assert Linear(np.eye(2), state_vars=["v", "w"]).input_ports == ("v", "w")

    @pytest.mark.parametrize("A", [np.ones(3), np.ones((2, 3))])
    def test_rejects_non_square(self, A):
        with pytest.raises(ConfigurationError, match="square"):
            Linear(A)

    def test_rejects_name_count(self):
        with pytest.raises(ConfigurationError, match="3 state variable names for a 2x2"):
            Linear(np.eye(2), state_vars=["a", "b", "c"])

    def test_dfun(self, rng, rtol):
        A = rng.normal(size=(3, 3))
        model = Linear(A)
        x, u = rng.normal(size=3), rng.normal(size=3)
        theta = {"gamma": jnp.asarray(-0.5)}
        np.testing.assert_allclose(
            model.dfun(jnp.asarray(x), theta, jnp.asarray(u)), A @ x - 0.5 * x + u, rtol=rtol
        )


class TestInputsAreAdditive:
    """`additive_ports` is a claim about f; check it: f(x, u) - f(x, 0) is u on those rows."""

    @pytest.mark.parametrize("model", [WilsonCowan(), Linear(np.eye(2) - 1.0)])
    def test_additive_ports(self, model, rng, rtol):
        theta = _theta(model)
        x = jnp.asarray(rng.uniform(0, 0.5, size=model.n_state))
        u = jnp.asarray(rng.normal(size=model.n_input_ports))
        delta = model.dfun(x, theta, u) - model.dfun(x, theta, jnp.zeros_like(u))
        for port, var in model.additive_ports.items():
            m, s = model.input_ports.index(port), model.state_vars.index(var)
            np.testing.assert_allclose(delta[s], u[m], rtol=rtol, atol=rtol)


class TestWilsonCowan:
    def test_sigmoid_vanishes_at_zero(self):
        # With no drive at all, the origin is a fixed point: S(0) = 0.
        model = WilsonCowan()
        theta = _theta(model) | {"P": jnp.asarray(0.0), "Q": jnp.asarray(0.0)}
        dx = model.dfun(jnp.zeros(2), theta, jnp.zeros(2))
        np.testing.assert_array_equal(dx, [0.0, 0.0])

    def test_observe_is_identity(self):
        model = WilsonCowan()
        x = jnp.asarray([0.2, 0.1])
        np.testing.assert_array_equal(model.observe(x, _theta(model)), x)
