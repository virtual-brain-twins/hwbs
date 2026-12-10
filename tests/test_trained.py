"""Trained models (trained-model-format.md): files a producer exported, reproduced against their
reference rollouts; the interface read from the metadata; validation (§6); and the models in a
network, the RSSM's normals drawn by the loop.

The fixtures in tests/data/trained/ are written by scripts/export_test_models.py: one per cell and
observation function, with random weights large enough that a wrong reading shows.
"""

import io
import json
import math
import runpy
from fractions import Fraction
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import hwbs
from hwbs import monitors, noise
from hwbs.errors import ConfigurationError, ParameterRangeWarning, PortError
from hwbs.models import RSSM, DeterministicRNN, ParamSpec, WilsonCowan
from hwbs.models.ann import MLP, Column, Scaling, cells, load

DATA = Path(__file__).parent / "data" / "trained"
FIXTURES = sorted(p.stem for p in DATA.glob("*.npz"))


def raw(name):
    """The JSON value of `meta` and the other entries of a fixture, to edit."""
    with np.load(DATA / f"{name}.npz", allow_pickle=False) as f:
        arrays = dict(f)
    return json.loads(str(arrays.pop("meta")[()])), arrays


def build(meta, arrays):
    """The model of a file's contents, as `from_file` reads it."""
    cls = RSSM if meta.get("model") == "rssm" else DeterministicRNN
    return cls._from_contents(meta, arrays, "model file 'm.npz'")


def save(path, meta, arrays):
    np.savez(path, meta=np.array(json.dumps(meta)), **arrays)
    return path


def theta_of(model, values):
    """`(n, d_theta)` values as the `Theta` of n nodes."""
    return {name: jnp.asarray(values[:, k]) for k, name in enumerate(model.param_spec)}


def rollout(model, x0, theta, inputs, epsilon=None):
    """States and observables of n nodes, by the model's own step and observe."""
    step = jax.vmap(
        model.step if epsilon is not None else lambda x, t, u, e: model.step(x, t, u, None)
    )
    observe = jax.vmap(model.observe)
    xs = [jnp.asarray(x0)]
    for k in range(len(inputs)):
        eps = None if epsilon is None else jnp.asarray(epsilon[k])
        xs.append(step(xs[-1], theta, jnp.asarray(inputs[k]), eps))
    return np.stack(xs), np.stack([observe(x, theta) for x in xs])


@pytest.mark.x64
@pytest.mark.parametrize("name", FIXTURES)
def test_reproduces_the_reference(name):
    """hwbs evaluates the F and g the producer exported, to round-off: the reference is float64."""
    model = load(DATA / f"{name}.npz")
    ref = model.reference
    x, y = rollout(
        model, ref["x0"], theta_of(model, ref["theta"]), ref["inputs"], ref.get("epsilon")
    )
    np.testing.assert_allclose(x, ref["x"], rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(y, ref["y"], rtol=1e-10, atol=1e-12)
    assert np.abs(np.diff(y, axis=0)).max() > 1e-3  # the rollout moves


def test_the_example_of_the_format(tmp_path, monkeypatch):
    """The minimal file of the format's Appendix A is valid, and passes its own §7 check."""
    monkeypatch.chdir(tmp_path)
    runpy.run_path(str(Path(__file__).parents[1] / "docs/reference/trained_model_example.py"))
    assert load(tmp_path / "minimal.npz").reference["x"].shape == (21, 3, 2)


def test_fixtures_cover_the_format():
    """Every cell and observation function of §5 is exercised by a fixture."""
    seen = set()
    for name in FIXTURES:
        meta, _ = raw(name)
        arch = meta["architecture"]
        seen.add((meta["model"], arch["cell"]["type"], arch.get("observation", {}).get("type")))
        transforms = set(arch["observable_transform"])
        seen |= {("transform", t) for t in transforms}
    assert seen >= {
        ("deterministic_rnn", "residual_mlp", "mlp"),
        ("deterministic_rnn", "lpv", "mlp"),
        ("deterministic_rnn", "gru", "mlp"),
        ("deterministic_rnn", "gru", "identity"),
        ("rssm", "gru", None),
        ("rssm", "lstm", None),
        ("transform", "identity"),
        ("transform", "exp"),
    }


class TestInterface:
    def test_deterministic_rnn(self):
        model = DeterministicRNN.from_file(DATA / "residual_mlp.npz")
        meta, _ = raw("residual_mlp")
        assert isinstance(model, hwbs.DiscreteModel)
        assert model.dt == 20.0
        assert model.state_vars == ("x0", "x1", "x2", "x3", "x4")
        assert model.input_ports == ("stim",)
        assert model.output_ports == ("A", "C")
        p = meta["parameters"][0]
        assert model.param_spec["p"] == ParamSpec(default=None, range=(p["min"], p["max"]))
        assert list(model.param_spec) == ["p", "q"]
        assert (model.stochastic, model.n_eps) == (False, 0)
        assert model.provenance["producer"].startswith("ndsr ")

    @pytest.mark.parametrize(
        ("name", "hidden"), [("rssm_gru", ("h", "s")), ("rssm_lstm", ("h", "c", "s"))]
    )
    def test_rssm(self, name, hidden):
        model = RSSM.from_file(DATA / f"{name}.npz")
        expected = [f"{v}{k}" for v in hidden for k in range(3 if v == "s" else 4)]
        assert model.state_vars == tuple(expected)
        assert (model.stochastic, model.n_eps) == (True, 3)
        assert not RSSM.from_file(DATA / f"{name}.npz", sample=False).stochastic

    def test_unsampled_is_the_prior_mean(self, rng):
        model = RSSM.from_file(DATA / "rssm_gru.npz", sample=False)
        x = jnp.asarray(rng.standard_normal(model.n_state))
        theta = {"p": jnp.asarray(0.5), "q": jnp.asarray(0.6)}
        u = jnp.asarray([5.0])
        np.testing.assert_array_equal(
            model.step(x, theta, u, None), model.step(x, theta, u, jnp.zeros(3))
        )

    def test_load_dispatches_on_the_model_type(self):
        assert type(load(DATA / "lpv.npz")) is DeterministicRNN
        assert type(load(DATA / "rssm_lstm.npz")) is RSSM

    @pytest.mark.parametrize(
        ("cls", "name", "match"),
        [
            (DeterministicRNN, "rssm_gru", "holds a 'rssm' model, not a 'deterministic_rnn'"),
            (RSSM, "lpv", "holds a 'deterministic_rnn' model, not a 'rssm'"),
        ],
    )
    def test_from_file_reads_its_own_type(self, cls, name, match):
        with pytest.raises(ConfigurationError, match=match):
            cls.from_file(DATA / f"{name}.npz")

    def test_dt_is_the_decimal_written(self):
        meta, arrays = raw("gru_no_inputs")
        meta["dt"] = 0.1
        subnet = hwbs.Subnetwork(build(meta, arrays), name="rnn", size=2)
        assert subnet._dt == Fraction(1, 10)

    def test_units_and_unbounded_ranges(self):
        meta, arrays = raw("residual_mlp")
        meta["parameters"][0] = {"name": "p", "units": "nS"}
        spec = build(meta, arrays).param_spec["p"]
        assert spec == ParamSpec(default=None, units="nS", range=(-math.inf, math.inf))

    def test_parameters_are_required(self):
        model = load(DATA / "residual_mlp.npz")
        with pytest.raises(ConfigurationError, match=r"required parameter\(s\) \['p', 'q'\]"):
            hwbs.Subnetwork(model, name="cortex", size=2)

    def test_the_training_range_warns(self):
        model = load(DATA / "residual_mlp.npz")
        subnet = hwbs.Subnetwork(
            model, name="cortex", size=3, parameters={"p": [0.5, 0.5, 2.0], "q": 0.5}
        )
        with pytest.warns(ParameterRangeWarning, match=r"'p' lies outside .* \[2\]"):
            hwbs.Network([subnet]).configure()

    def test_a_latent_state_takes_noise_by_name(self):
        subnet = hwbs.Subnetwork(
            load(DATA / "rssm_gru.npz"), name="cortex", size=2, parameters={"p": 0.5, "q": 0.5}
        )
        subnet.set_state_noise("s0", sigma=0.01)
        with pytest.raises(PortError, match="'stim' is not a state variable"):
            subnet.set_state_noise("stim", sigma=0.01)

    def test_mixed_transforms_keep_a_finite_gradient(self):
        """An identity observable large enough that exp of it overflows."""
        model = load(DATA / "gru_no_inputs.npz")
        assert list(model._exp) == [False, True]

        def first(scale):
            return model._output(jnp.asarray([scale, 0.0]))[0]

        assert np.isfinite(float(jax.grad(first)(1e3)))


def mlp_of(arrays, prefix):
    layers = []
    while f"{prefix}/W{len(layers)}" in arrays:
        k = len(layers)
        layers.append((arrays[f"{prefix}/W{k}"], arrays[f"{prefix}/b{k}"]))
    return MLP(layers, "relu")


def scalings_of(arrays) -> dict[str, Any]:
    return {
        f"{g}_scaling": Scaling(arrays[f"{g}_scaling/mu"], arrays[f"{g}_scaling/sd"])
        for g in ("input", "parameter", "observable")
    }


def columns_of(meta):
    return {
        group: [Column(**c) for c in meta[group]]
        for group in ("inputs", "parameters", "observables")
    }


def gru(d_x, d_v, rng, gates=3):
    w = lambda *shape: 0.3 * rng.standard_normal(shape)  # noqa: E731
    return dict(
        W_ih=w(gates * d_x, d_v), W_hh=w(gates * d_x, d_x), b_ih=w(gates * d_x), b_hh=w(gates * d_x)
    )


def same(model, other, rng):
    """step and observe agree bitwise at a random point."""
    x = jnp.asarray(rng.standard_normal(model.n_state))
    theta = {name: jnp.asarray(0.5) for name in model.param_spec}
    u = jnp.asarray(rng.standard_normal(model.n_input_ports))
    eps = jnp.asarray(rng.standard_normal(model.n_eps)) if model.stochastic else None
    np.testing.assert_array_equal(model.step(x, theta, u, eps), other.step(x, theta, u, eps))
    np.testing.assert_array_equal(model.observe(x, theta), other.observe(x, theta))


class TestParts:
    """Models built from their parts, as a user would: the same model as the file's, the
    defaults, and the checks each part and each constructor make."""

    def test_a_deterministic_rnn_from_its_parts_is_the_files(self, rng):
        meta, a = raw("lpv")
        cell = cells.LPV(
            **{k: a[f"cell/{k}"] for k in ("W_diag", "b_diag", "W_u", "b_u", "W_v", "b_v")},
            offset=mlp_of(a, "cell/offset"),
        )
        model = DeterministicRNN(
            dt=20.0,
            **columns_of(meta),
            cell=cell,
            observation=mlp_of(a, "observation"),
            readout=[4, 0, 2],
            observable_transform=["identity", "exp"],
            **scalings_of(a),
        )
        same(model, load(DATA / "lpv.npz"), rng)
        assert model.reference == {} and model.provenance == {}

    def test_an_rssm_from_its_parts_is_the_files(self, rng):
        meta, a = raw("rssm_lstm")
        model = RSSM(
            dt=20.0,
            **columns_of(meta),
            cell=cells.LSTM(*(a[f"cell/{k}"] for k in ("W_ih", "W_hh", "b_ih", "b_hh"))),
            prior=mlp_of(a, "prior"),
            decoder=mlp_of(a, "decoder"),
            observable_transform=["identity", "exp"],
            **scalings_of(a),
        )
        same(model, load(DATA / "rssm_lstm.npz"), rng)

    def test_a_residual_mlp_from_its_parts_is_the_files(self, rng):
        meta, a = raw("residual_mlp_alpha")
        model = DeterministicRNN(
            dt=20.0,
            **columns_of(meta),
            cell=cells.ResidualMLP(mlp_of(a, "cell"), a["cell/alpha"], with_tanh=False),
            observation=mlp_of(a, "observation"),
            observable_transform=["identity", "exp"],
            **scalings_of(a),
        )
        same(model, load(DATA / "residual_mlp_alpha.npz"), rng)

    def test_defaults(self, rng):
        """Names for columns, no scaling, identity transforms and observation: the observables
        are the first state variables, and the cell sees the inputs and parameters as they are."""
        cell = cells.GRU(**gru(4, 3, rng))
        model = DeterministicRNN(
            dt=0.5, inputs=["u"], parameters=["a", "b"], observables=["y0", "y1"], cell=cell
        )
        assert model.param_spec["a"] == ParamSpec()
        x = jnp.asarray(rng.standard_normal(4))
        theta = {"a": jnp.asarray(0.2), "b": jnp.asarray(-0.4)}
        got = model.step(x, theta, jnp.asarray([1.5]), None)
        np.testing.assert_array_equal(got, cell(jnp.asarray([1.5, 0.2, -0.4]), x)[0])
        np.testing.assert_array_equal(model.observe(x, theta), x[:2])

    def test_the_readout_defaults_to_the_whole_state(self, rng):
        observation = MLP([(rng.standard_normal((1, 4)), np.zeros(1))])
        model = DeterministicRNN(
            dt=1.0,
            inputs=[],
            parameters=[],
            observables=["y"],
            cell=cells.GRU(**gru(4, 0, rng)),
            observation=observation,
        )
        assert model.readout == (0, 1, 2, 3)

    def test_a_built_model_simulates(self, rng):
        model = RSSM(
            dt=10.0,
            inputs=["u"],
            parameters=[],
            observables=["y"],
            cell=cells.GRU(**gru(3, 2 + 1, rng)),
            prior=MLP([(0.3 * rng.standard_normal((4, 3)), np.zeros(4))]),
            decoder=MLP([(0.3 * rng.standard_normal((2, 5)), np.zeros(2))]),
        )
        assert model.state_vars == ("h0", "h1", "h2", "s0", "s1")
        res = drive(model, 2).simulate(init={"ann": "zeros"}, T=100.0)
        assert res["ann"][0].data.shape == (10, 2, 1)
        assert np.all(np.isfinite(res["ann"][0].data))

    @pytest.mark.parametrize(
        ("make", "match"),
        [
            (lambda r: Column(""), "a column's name must be a non-empty string"),
            (lambda r: Column("p", min=1.0, max=0.0), "column 'p' has min 1.0 > max 0.0"),
            (lambda r: Column("p", min=math.nan), "column 'p': min must be finite"),
            (lambda r: MLP([]), "MLP: no layers"),
            (lambda r: MLP([(np.eye(2), np.zeros(2))], "gelu"), "MLP: unknown activation 'gelu'"),
            (
                lambda r: MLP([(np.eye(2), np.zeros(2)), (np.eye(3), np.zeros(3))]),
                r"MLP array 'W1' has shape \(3, 3\); expected \(\*, 2\) = \(\*, rows of W0\)",
            ),
            (
                lambda r: MLP([(np.eye(2), np.zeros(3))]),
                r"MLP array 'b0' has shape \(3,\); expected \(2,\)",
            ),
            (
                lambda r: MLP([(np.ones(2), np.zeros(2))]),
                r"MLP array 'W0' has shape \(2,\); expected 2-D",
            ),
            (
                lambda r: MLP([(np.full((1, 1), np.inf), np.zeros(1))]),
                "MLP array 'W0' has non-finite values",
            ),
            (
                lambda r: Scaling([0.0], [0.0]),
                "Scaling array 'sd' has entries that are not positive",
            ),
            (
                lambda r: cells.GRU(**{**gru(4, 2, r), "b_hh": np.zeros(11)}),
                r"GRU array 'b_hh' has shape \(11,\); expected \(12,\) = \(3 d_x,\)",
            ),
            (
                lambda r: cells.ResidualMLP(MLP([(np.eye(2), np.zeros(2))]), np.ones(3), True),
                "ResidualMLP: the MLP takes 2 inputs and gives 2 outputs",
            ),
            (
                lambda r: cells.ResidualMLP(MLP([(np.eye(2), np.zeros(2))]), np.ones(2), 1),  # pyright: ignore[reportArgumentType]
                "ResidualMLP: with_tanh must be a boolean",
            ),
        ],
    )
    def test_a_part_checks_itself(self, rng, make, match):
        with pytest.raises(ConfigurationError, match=match):
            make(rng)

    @pytest.mark.parametrize(
        ("change", "match"),
        [
            ({"dt": 0.0}, "DeterministicRNN: dt must be positive"),
            ({"inputs": ["u", "u"]}, r"repeated input name\(s\) \['u'\]"),
            ({"observables": []}, "there are no observables"),
            (
                {"observables": [Column("y0", min=0.0), "y1"]},
                r"observable\(s\) \['y0'\] have a range",
            ),
            ({"parameters": ["a"]}, r"the cell takes 3 inputs; expected d_I \+ d_θ = 2"),
            ({"readout": [0, 1]}, "a readout is given, but no observation MLP"),
            (
                {"observables": ["y"] + [f"z{k}" for k in range(4)]},
                "the first d_y = 5 state variables",
            ),
            (
                {"input_scaling": Scaling([0.0, 0.0], [1.0, 1.0])},
                "input_scaling has size 2; expected d_I = 1",
            ),
            (
                {"observable_transform": ["exp"]},
                "observable_transform has 1 entries; expected one per",
            ),
            (
                {"observable_transform": ["exp", "log"]},
                r"unknown observable transform\(s\) \['log'\]",
            ),
            ({"cell": "gru"}, "the cell is a str; expected a ResidualMLP, LPV or GRU"),
            (
                {"observation": MLP([(np.ones((2, 2)), np.zeros(2))]), "readout": [0, 4]},
                r"the readout \[0, 4\] has an index outside the state, \[0, 4\)",
            ),
            (
                {"observation": MLP([(np.ones((2, 2)), np.zeros(2))]), "readout": [0]},
                "the observation MLP takes 2 inputs; expected one per readout index, 1",
            ),
            (
                {"observation": MLP([(np.ones((3, 2)), np.zeros(3))]), "readout": [0, 1]},
                "the observation MLP gives 3 outputs; expected one per observable, 2",
            ),
        ],
    )
    def test_a_deterministic_rnn_checks_its_parts_fit(self, rng, change, match):
        kwargs = dict(
            dt=1.0,
            inputs=["u"],
            parameters=["a", "b"],
            observables=["y0", "y1"],
            cell=cells.GRU(**gru(4, 3, rng)),
        )
        with pytest.raises(ConfigurationError, match=match):
            DeterministicRNN(**{**kwargs, **change})

    @pytest.mark.parametrize(
        ("change", "match"),
        [
            ({"cell": "lpv"}, "RSSM: the cell is a str; expected a GRU or LSTM"),
            (
                {"prior": MLP([(np.ones((4, 2)), np.zeros(4))])},
                "the prior takes 2 inputs; expected d_h = 3",
            ),
            (
                {"prior": MLP([(np.ones((3, 3)), np.zeros(3))])},
                "the prior gives 3 outputs; expected an even",
            ),
            (
                {"decoder": MLP([(np.ones((2, 4)), np.zeros(2))])},
                r"the decoder takes 4 inputs; expected d_h \+ d_s = 5",
            ),
            (
                {"decoder": MLP([(np.ones((1, 5)), np.zeros(1))])},
                "the decoder gives 1 outputs; expected 2 d_y = 2",
            ),
            ({"inputs": []}, r"the cell takes 3 inputs; expected d_s \+ d_I \+ d_θ = 2"),
        ],
    )
    def test_an_rssm_checks_its_parts_fit(self, rng, change, match):
        kwargs = dict(
            dt=1.0,
            inputs=["u"],
            parameters=[],
            observables=["y"],
            cell=cells.GRU(**gru(3, 3, rng)),
            prior=MLP([(np.ones((4, 3)), np.zeros(4))]),
            decoder=MLP([(np.ones((2, 5)), np.zeros(2))]),
        )
        with pytest.raises(ConfigurationError, match=match):
            RSSM(**{**kwargs, **change})


def edit_meta(change):
    def apply(meta, arrays):
        change(meta)
        return meta, arrays

    return apply


def edit_arrays(**changes):
    """Replace arrays by a function of the current ones, or remove them with None."""

    def apply(meta, arrays):
        for key, value in changes.items():
            if value is None:
                del arrays[key]
            else:
                arrays[key] = value(arrays)
        return meta, arrays

    return apply


def _set(path, value):
    def change(meta):
        *head, last = path
        target = meta
        for p in head:
            target = target[p]
        if value is _DELETE:
            del target[last]
        else:
            target[last] = value

    return edit_meta(change)


_DELETE = object()
_ARCH = ("architecture",)


def _npy(array):
    """A plain .npy file's bytes, for a path that ends in .npz."""
    buffer = io.BytesIO()
    np.save(buffer, array)
    return buffer.getvalue()


class TestValidation:
    """Each rule of §6, broken once in an otherwise valid file."""

    @pytest.mark.parametrize(
        ("name", "edit", "match"),
        [
            ("lpv", _set(("format",), "other"), r"meta.format is 'other'; expected"),
            ("lpv", _set(("version",), "0.2"), "meta.version '0.2' is not one this reader reads"),
            ("lpv", _set(("version",), 1), "meta.version 1 is not one this reader reads; it reads"),
            ("lpv", _set(("dt",), _DELETE), r"meta lacks the required member\(s\) \['dt'\]"),
            ("lpv", _set(("note",), 1), r"meta has unknown member\(s\) \['note'\]"),
            ("lpv", _set(("model",), "ode"), "unknown meta.model 'ode'"),
            ("lpv", _set(("dt",), 0), "meta.dt must be a positive number of ms, got 0"),
            ("lpv", _set(("dt",), "20"), "meta.dt must be a positive number of ms, got '20'"),
            ("lpv", _set(("observables",), []), "meta.observables is empty"),
            (
                "lpv",
                _set(("inputs", 0, "name"), ""),
                r"meta.inputs\[0\]: a column's name must be a non-empty string",
            ),
            (
                "lpv",
                _set(("parameters", 1, "name"), "p"),
                r"meta.parameters repeats the name\(s\) \['p'\]",
            ),
            (
                "lpv",
                _set(("parameters", 0, "min"), 9.0),
                r"meta.parameters\[0\]: column 'p' has min 9.0 > max",
            ),
            (
                "lpv",
                _set(("observables", 0, "type"), "count"),
                r"meta.observables\[0\] has unknown member\(s\) \['type'\]",
            ),
            (
                "lpv",
                _set(("observables", 0, "min"), 0.0),
                r"meta.observables\[0\] has unknown member\(s\) \['min'\]",
            ),
            ("lpv", _set((*_ARCH, "activation"), "gelu"), "unknown meta.architecture.activation"),
            (
                "lpv",
                _set((*_ARCH, "observable_transform"), ["exp"]),
                "observable_transform must list one transform per observable, 2",
            ),
            (
                "lpv",
                _set((*_ARCH, "observable_transform"), ["exp", "log"]),
                r"unknown observable transform\(s\) \['log'\]",
            ),
            (
                "lpv",
                _set((*_ARCH, "cell", "type"), "lstm"),
                "cell.type 'lstm' is not a cell of the model type 'deterministic_rnn'",
            ),
            (
                "residual_mlp",
                _set((*_ARCH, "cell", "with_tanh"), _DELETE),
                r"cell lacks the required member\(s\) \['with_tanh'\]",
            ),
            (
                "residual_mlp",
                _set((*_ARCH, "cell", "with_tanh"), 1),
                "cell.with_tanh must be a boolean",
            ),
            (
                "gru_identity",
                _set((*_ARCH, "cell", "with_tanh"), True),
                r"cell has unknown member\(s\) \['with_tanh'\]",
            ),
            (
                "lpv",
                _set((*_ARCH, "observation"), _DELETE),
                r"architecture lacks the required member\(s\) \['observation'\]",
            ),
            (
                "rssm_gru",
                _set((*_ARCH, "observation"), {"type": "identity"}),
                r"architecture has unknown member\(s\) \['observation'\]",
            ),
            ("lpv", _set((*_ARCH, "observation", "type"), "linear"), "observation.type 'linear'"),
            (
                "lpv",
                _set((*_ARCH, "observation", "readout"), [4, 0, 4]),
                r"readout repeats an index: \[4, 0, 4\]",
            ),
            (
                "lpv",
                _set((*_ARCH, "observation", "readout"), [4, 0, 5]),
                r"readout \[4, 0, 5\] has an index outside the state, \[0, 5\)",
            ),
            (
                "lpv",
                _set((*_ARCH, "observation", "readout"), []),
                "readout must be a non-empty list",
            ),
            ("lpv", _set(("provenance",), []), "meta.provenance must be a JSON object"),
            ("lpv", edit_arrays(**{"cell/b_v": None}), "missing array 'cell/b_v'"),
            (
                "lpv",
                edit_arrays(**{"cell/extra": lambda a: a["cell/b_v"]}),
                r"array\(s\) \['cell/extra'\] are not defined by the architecture",
            ),
            (
                "lpv",
                edit_arrays(**{"cell/b_v": lambda a: a["cell/b_v"].astype(np.int64)}),
                "array 'cell/b_v' has dtype int64; expected floating point",
            ),
            (
                "lpv",
                edit_arrays(**{"cell/b_v": lambda a: np.full_like(a["cell/b_v"], np.nan)}),
                "array 'cell/b_v' has non-finite values",
            ),
            (
                "lpv",
                edit_arrays(**{"cell/W_v": lambda a: a["cell/W_v"][:, 1:]}),
                r"array 'cell/W_v' has shape \(10, 2\); expected \(10, 3\) = \(d_x R, d_v\)",
            ),
            (
                "lpv",
                edit_arrays(
                    **{
                        "cell/W_u": lambda a: a["cell/W_u"][1:],
                        "cell/b_u": lambda a: a["cell/b_u"][1:],
                    }
                ),
                "array 'cell/W_u' has 9 rows, which is no multiple of d_x = 5",
            ),
            (
                "lpv",
                edit_arrays(**{"input_scaling/sd": lambda a: -a["input_scaling/sd"]}),
                "array 'input_scaling/sd' has entries that are not positive",
            ),
            (
                "lpv",
                edit_arrays(**{"parameter_scaling/mu": lambda a: a["parameter_scaling/mu"][:1]}),
                r"array 'parameter_scaling/mu' has shape \(1,\), but array "
                r"'parameter_scaling/sd' has \(2,\); expected the same",
            ),
            (
                "residual_mlp",
                edit_arrays(**{"cell/W0": lambda a: a["cell/W0"][:, 1:]}),
                r"DeterministicRNN: the cell takes 2 inputs; expected d_I \+ d_θ = 3",
            ),
            (
                "residual_mlp",
                edit_arrays(**{"cell/W1": lambda a: a["cell/W1"][:, 1:]}),
                r"array 'cell/W1' has shape \(5, 7\); expected \(\*, 8\) = \(\*, rows of cell/W0\)",
            ),
            (
                "residual_mlp",
                edit_arrays(
                    **{
                        "cell/W2": lambda a: np.eye(4, 5),
                        "cell/b2": lambda a: np.zeros(4),
                    }
                ),
                r"ResidualMLP 'cell': the MLP takes 8 inputs and gives 4 outputs; expected "
                r"d_x \+ d_v and d_x, with d_x = 5 from alpha",
            ),
            (
                "gru_identity",
                edit_arrays(**{"cell/W_hh": lambda a: a["cell/W_hh"][1:]}),
                r"array 'cell/W_hh' has shape \(14, 5\); expected \(15, 5\) = \(3 d_x, d_x\)",
            ),
            (
                "rssm_gru",
                edit_arrays(
                    **{
                        "prior/W1": lambda a: a["prior/W1"][1:],
                        "prior/b1": lambda a: a["prior/b1"][1:],
                    }
                ),
                "RSSM: the prior gives 5 outputs; expected an even number",
            ),
            (
                "rssm_lstm",
                edit_arrays(**{"decoder/W0": lambda a: a["decoder/W0"][:, 1:]}),
                r"RSSM: the decoder takes 6 inputs; expected d_h \+ d_s = 7",
            ),
            (
                "rssm_lstm",
                edit_arrays(**{"cell/W_ih": lambda a: a["cell/W_ih"][:, 1:]}),
                r"RSSM: the cell takes 5 inputs; expected d_s \+ d_I \+ d_θ = 6",
            ),
            (
                "rssm_gru",
                edit_arrays(**{"reference/y": None}),
                r"the reference rollout is incomplete; missing \['reference/y'\]",
            ),
            (
                "lpv",
                edit_arrays(**{"reference/epsilon": lambda a: np.zeros((20, 3, 1))}),
                r"unknown reference entries \['reference/epsilon'\]",
            ),
            (
                "rssm_gru",
                edit_arrays(**{"reference/epsilon": lambda a: a["reference/epsilon"][:, :, 1:]}),
                r"'reference/epsilon' has shape \(20, 3, 2\); expected \(20, 3, 3\)",
            ),
        ],
    )
    def test_rejects(self, name, edit, match):
        meta, arrays = edit(*raw(name))
        with pytest.raises(ConfigurationError, match=match):
            build(meta, arrays)

    def test_identity_observation_reads_no_more_than_the_state(self):
        meta, arrays = raw("gru_identity")
        meta["observables"] = [{"name": f"o{k}"} for k in range(6)]
        meta["architecture"]["observable_transform"] = ["identity"] * 6
        arrays["observable_scaling/mu"] = np.zeros(6)
        arrays["observable_scaling/sd"] = np.ones(6)
        with pytest.raises(
            ConfigurationError, match="the observables are the first d_y = 6 state variables"
        ):
            build(meta, arrays)

    def test_an_input_named_like_a_state_variable(self):
        """Allowed: state noise is set per state variable, and input noise per port."""
        meta, arrays = raw("residual_mlp")
        meta["inputs"][0]["name"] = "x1"
        subnet = hwbs.Subnetwork(
            build(meta, arrays), name="m", size=2, parameters={"p": 0.5, "q": 0.5}
        )
        subnet.set_state_noise("x1", sigma=0.01)
        subnet.set_input_noise("x1", sigma=0.02)
        assert set(subnet.state_noise) == {"x1"}
        assert set(subnet.input_noise) == {"x1"}

    def test_errors_name_the_file(self, tmp_path):
        meta, arrays = raw("lpv")
        meta["version"] = "7.0"
        path = save(tmp_path / "m.npz", meta, arrays)
        with pytest.raises(ConfigurationError, match=r"model file '.*m\.npz': meta.version '7.0'"):
            load(path)

    def test_optional_parts(self):
        """No reference, columns without ranges or units, and any provenance."""
        meta, arrays = raw("rssm_gru")
        arrays = {k: v for k, v in arrays.items() if not k.startswith("reference/")}
        meta["inputs"] = [{"name": "stim"}]
        meta["provenance"] = {"anything": [1, {"goes": None}]}
        del meta["parameters"][0]["max"]
        model = build(meta, arrays)
        assert model.reference == {}
        assert model.param_spec["p"].range[1] == math.inf
        meta.pop("provenance")
        assert build(meta, arrays).provenance == {}

    @pytest.mark.parametrize(
        ("write", "match"),
        [
            (lambda p: np.savez(p, w=np.zeros(2)), "no 'meta' entry"),
            (lambda p: np.savez(p, meta=np.array("{")), "'meta' is not valid JSON"),
            (lambda p: np.savez(p, meta=np.array(["{}"])), "'meta' must be a 0-d string array"),
            (
                lambda p: np.savez(p, meta=np.array("{}"), w=np.array([None])),
                "entry 'w' is not an array",
            ),
            (lambda p: p.write_bytes(_npy(np.zeros(2))), "not an .npz archive"),
            (lambda p: p.write_text("not a zip"), "cannot be read"),
        ],
    )
    def test_container(self, tmp_path, write, match):
        path = tmp_path / "m.npz"
        write(path)
        with pytest.raises(ConfigurationError, match=match):
            load(path)


def drive(model, n, **parameters):
    """A subnetwork of `n` uncoupled nodes, every output recorded."""
    subnet = hwbs.Subnetwork(model, name="ann", size=n, parameters=parameters)
    subnet.set_monitors(monitors.Raw(list(model.output_ports)))
    return hwbs.Network([subnet])


class TestNetwork:
    def test_a_deterministic_rnn_runs_its_reference(self, rtol):
        """Without inputs, the reference rollout is what a simulation of the nodes gives."""
        model = load(DATA / "gru_no_inputs.npz")
        ref = model.reference
        res = drive(model, 3).simulate(init={"ann": ref["x0"]}, T=20 * 20.0)
        np.testing.assert_allclose(res["ann"][0].data, ref["y"][1:], rtol=100 * rtol)

    @pytest.mark.parametrize("name", ["rssm_gru", "rssm_lstm"])
    def test_the_loop_draws_the_rssm_normals(self, name, rng, rtol):
        """The step's normals are those of the model's consumer key, step j drawing with j
        folded in, as `(n_nodes, d_s)` -- as for state and input noise."""
        model = load(DATA / f"{name}.npz")
        n, K = 3, 6
        theta = rng.uniform(0.2, 0.8, (n, 2))
        x0 = 0.5 * rng.standard_normal((n, model.n_state))
        net = drive(model, n, p=theta[:, 0], q=theta[:, 1])
        res = net.simulate(init={"ann": x0}, T=K * 20.0, key=7)

        dtype = res["ann"][0].data.dtype
        (k_model,) = jax.random.split(jax.random.split(jax.random.key(7), 1)[0], 1)
        eps = [
            jax.random.normal(noise.step_key(k_model, jnp.asarray(j)), (n, model.n_eps), dtype)
            for j in range(K)
        ]
        _, y = rollout(model, x0, theta_of(model, theta), np.zeros((K, n, 1)), eps)
        np.testing.assert_allclose(res["ann"][0].data, y[1:], rtol=100 * rtol)

    def test_grad_and_vmap_over_theta(self):
        model = load(DATA / "residual_mlp.npz")
        net = drive(model, 2, p=0.5, q=0.5)
        x0 = np.full((2, model.n_state), 0.1)

        def cost(p):
            res = net.simulate(
                init={"ann": x0}, T=100.0, parameters={"ann": {"parameters": {"p": p}}}
            )
            return jnp.sum(res["ann"][0].data)

        assert np.isfinite(float(jax.grad(cost)(0.5)))
        swept = jax.vmap(cost)(jnp.asarray([0.3, 0.5]))
        np.testing.assert_allclose(swept[1], cost(0.5), rtol=1e-5)
        assert swept[0] != swept[1]

    def test_a_full_network_around_an_rssm(self):
        """A trained RSSM in a network that uses most features: delays, h_post, input and
        state noise, BOLD, a faster Wilson-Cowan subnetwork both ways, and warm-up."""
        model = RSSM.from_file(DATA / "rssm_gru.npz")
        n1, n2 = 10, 2
        cortex = hwbs.Subnetwork(model, name="cortex", size=n1, parameters={"p": 0.5, "q": 0.5})
        lengths = 10.0 + 50.0 * np.abs(np.subtract.outer(np.arange(n1), np.arange(n1)))
        cortex.connect(
            weights=np.ones((n1, n1)) / n1, source="A", target="stim", lengths=lengths, velocity=3.0
        )
        cortex.set_post("stim", "tanh")
        cortex.set_input_noise("stim", sigma=0.1)
        cortex.set_state_noise("s0", sigma=0.01)
        cortex.set_monitors(
            monitors.TemporalAverage(["A", "C"], dt=100.0, reduce_ports="none"),
            monitors.Bold(["A", "C"], reduce_ports="mean", dt=2000.0),
        )
        thalamus = hwbs.Subnetwork(
            WilsonCowan(), name="thalamus", size=n2, method="heun_stochastic", dt=0.5
        )
        thalamus.set_state_noise("e", sigma=0.1)
        thalamus.set_monitors(monitors.TemporalAverage("e", dt=100.0))
        net = hwbs.Network([cortex, thalamus])
        net.connect(
            source=(cortex, "C"),
            target=(thalamus, "e"),
            weights=np.full((n2, n1), 0.01),
            bridge="linear",
        )
        net.connect(
            source=(thalamus, "e"),
            target=(cortex, "stim"),
            weights=np.full((n1, n2), 0.1),
            bridge="mean",
        )
        res = net.simulate(init={"cortex": "zeros", "thalamus": "zeros"}, T=4000.0, warmup=200.0)
        assert res["cortex"][0].data.shape == (40, n1, 2)
        assert res["cortex"][1].data.shape == (2, n1, 1)
        assert res["thalamus"][0].data.shape == (40, n2, 1)
        for name in ("cortex", "thalamus"):
            for series in res[name]:
                assert np.all(np.isfinite(series.data))
