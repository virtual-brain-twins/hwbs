import jax.numpy as jnp
import numpy as np
import pytest

from hwbs.errors import ConfigurationError
from hwbs.models import (
    ContinuousModel,
    DiscreteModel,
    JansenRit,
    Linear,
    MontbrioPazoRoxin,
    ParamSpec,
    ReducedWongWang,
    WilsonCowan,
)
from hwbs.models.base import validate_model


def _theta(model):
    return {k: jnp.asarray(v.default) for k, v in model.param_spec.items()}


class _Minimal(ContinuousModel):
    state_vars = ("a", "b")
    input_ports = ("a", "drive")
    output_ports = ("a",)
    param_spec = {}  # noqa: RUF012

    def dfun(self, x, theta, u):
        return -x

    def observe(self, x, theta):
        return x[:1]


class TestDeclarations:
    @pytest.mark.parametrize(
        "model",
        [
            WilsonCowan(),
            Linear(),
            Linear(np.eye(3)),
            JansenRit(),
            ReducedWongWang(),
            MontbrioPazoRoxin(),
        ],
    )
    def test_library_models_are_consistent(self, model):
        validate_model(model)
        assert isinstance(model, ContinuousModel)
        assert not isinstance(model, DiscreteModel)

    def test_counts(self):
        wc = WilsonCowan()
        assert (wc.n_state, wc.n_input_ports, wc.n_output_ports) == (2, 2, 2)
        model = _Minimal()
        assert (model.n_state, model.n_input_ports, model.n_output_ports) == (2, 2, 1)

    def test_ports(self):
        wc = WilsonCowan()
        assert wc.input_ports == ("e", "i")
        assert wc.output_ports == ("e", "i")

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
    """The docstring claims a plain `+ u`, each port feeding its namesake: f(x, u) - f(x, 0) is
    u."""

    @pytest.mark.parametrize("model", [Linear(np.eye(2) - 1.0)])
    def test_inputs_are_additive(self, model, rng, rtol):
        assert model.input_ports == model.state_vars
        theta = _theta(model)
        x = jnp.asarray(rng.uniform(0, 0.5, size=model.n_state))
        u = jnp.asarray(rng.normal(size=model.n_input_ports))
        delta = model.dfun(x, theta, u) - model.dfun(x, theta, jnp.zeros_like(u))
        np.testing.assert_allclose(delta, u, rtol=rtol, atol=rtol)


class TestWilsonCowan:
    def test_sigmoid_vanishes_at_zero(self):
        # With no drive at all, the origin is a fixed point: S(0) = 0.
        model = WilsonCowan()
        theta = _theta(model) | {"P": jnp.asarray(0.0), "Q": jnp.asarray(0.0)}
        dx = model.dfun(jnp.zeros(2), theta, jnp.zeros(2))
        np.testing.assert_array_equal(dx, [0.0, 0.0])

    def test_response_to_input_saturates(self):
        # The input is inside the sigmoid, so e is bounded whatever the input: e = 0.5 decays under
        # any excitation, e = -0.01 recovers under any inhibition (the shifted S is >= -0.0055).
        model = WilsonCowan()
        theta = _theta(model)
        assert model.dfun(jnp.asarray([0.5, 0.0]), theta, jnp.asarray([1e3, 0.0]))[0] < 0.0
        assert model.dfun(jnp.asarray([-0.01, 0.0]), theta, jnp.asarray([-1e3, 0.0]))[0] > 0.0

    def test_observe_is_identity(self):
        model = WilsonCowan()
        x = jnp.asarray([0.2, 0.1])
        np.testing.assert_array_equal(model.observe(x, _theta(model)), x)


class TestTVBForms:
    """The models in the form of TVB's: derivatives at a fixed state and input, with TVB's
    defaults, against the values TVB's own `dfun` returns (tvb-library at the pinned commit)."""

    @pytest.mark.parametrize(
        ("model", "overrides", "x", "u", "expected"),
        [
            (
                JansenRit(),
                {},
                [0.01, 12.0, 15.0, 0.05, -0.3, 0.8],
                [0.15],
                [0.05, -0.3, 0.8, -0.010086351514598215, 0.07573776392226317, -0.10783916240881991],
            ),
            (ReducedWongWang(), {}, [0.3], [0.5], [0.010164125382832276]),
            # TVB's long-range coupling 0.7 on E, and local coupling 0.4 (E + I) on both.
            (
                WilsonCowan(),
                {
                    "c_ee": 12.0,
                    "c_ei": 4.0,
                    "c_ie": 13.0,
                    "c_ii": 11.0,
                    "a_e": 1.2,
                    "thr_e": 2.8,
                    "a_i": 1.0,
                    "thr_i": 4.0,
                    "P": 0.0,
                },
                [0.3, 0.2],
                [0.7 + 0.4 * 0.5, 0.4 * 0.5],
                [0.019904733203932583, -0.012711151101318291],
            ),
            (
                MontbrioPazoRoxin(),
                {"cr": 0.7, "cv": 0.3},
                [0.4, -1.2],
                [0.5, -0.8],
                [-0.6416901138162092, 0.970863295825702],
            ),
        ],
        ids=["JansenRit", "ReducedWongWang", "WilsonCowan", "MontbrioPazoRoxin"],
    )
    def test_dfun_matches_tvb(self, model, overrides, x, u, expected, rtol):
        theta = _theta(model) | {k: jnp.asarray(v) for k, v in overrides.items()}
        dx = model.dfun(jnp.asarray(x), theta, jnp.asarray(u))
        np.testing.assert_allclose(dx, expected, rtol=rtol)
