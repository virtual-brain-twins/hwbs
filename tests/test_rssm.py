"""The RSSM: its equations against an independent NumPy reading of the module docstring, the
file layout, sampling, and the usage-sketch network with warm-up as the latent init."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import hwbs
from hwbs import monitors
from hwbs.errors import ConfigurationError, ParameterRangeWarning
from hwbs.models import RSSM, ParamSpec, WilsonCowan

D_H, D_Z = 5, 3
INPUTS = ("iL3E", "iL4E")
OUTPUTS = ("L23E", "L4E", "L5E", "L6E")
PARAMETERS = {
    "excitability": ParamSpec(default=0.0, range=(-1.0, 1.0)),
    "gain": ParamSpec(default=1.0),
}


def random_weights(rng, scale=0.3):
    """Small weights, so that the recurrence contracts. Two embedding and two prior layers,
    one decoder layer: every layer count the docstring distinguishes."""
    d_h, d_z, d_theta = D_H, D_Z, len(PARAMETERS)
    n_in, n_out = len(INPUTS), len(OUTPUTS)

    def dense(out, inp):
        return scale * rng.standard_normal((out, inp)), scale * rng.standard_normal(out)

    shapes = {
        "embed": [(6, d_z + n_in + d_theta), (7, 6)],
        "prior": [(8, d_h), (2 * d_z, 8)],
        "decoder": [(n_out, d_h + d_z + d_theta)],
    }
    weights = {}
    for group, layers in shapes.items():
        for k, shape in enumerate(layers):
            weights[f"{group}/W{k}"], weights[f"{group}/b{k}"] = dense(*shape)
    weights["gru/W_ih"], weights["gru/b_ih"] = dense(3 * d_h, 7)
    weights["gru/W_hh"], weights["gru/b_hh"] = dense(3 * d_h, d_h)
    return weights


def make_rssm(rng, sample=True, **kwargs):
    return RSSM(
        random_weights(rng, **kwargs),
        dt=20.0,
        input_ports=INPUTS,
        output_ports=OUTPUTS,
        parameters=PARAMETERS,
        sample=sample,
    )


# --- An independent reading of the equations, in NumPy -------------------------------------


def _elu(v):
    return np.where(v > 0, v, np.expm1(np.minimum(v, 0)))


def _sigmoid(v):
    return 1 / (1 + np.exp(-v))


def _mlp(w, group, v, last):
    n = sum(1 for key in w if key.startswith(f"{group}/W"))
    for k in range(n):
        v = w[f"{group}/W{k}"] @ v + w[f"{group}/b{k}"]
        if last or k < n - 1:
            v = _elu(v)
    return v


def reference_step(w, x, theta, u):
    """(h', mean of z', scale of z')."""
    h, z = x[:D_H], x[D_H:]
    e = _mlp(w, "embed", np.concatenate([z, u, theta]), last=True)
    gi = w["gru/W_ih"] @ e + w["gru/b_ih"]
    gh = w["gru/W_hh"] @ h + w["gru/b_hh"]
    r = _sigmoid(gi[:D_H] + gh[:D_H])
    g = _sigmoid(gi[D_H : 2 * D_H] + gh[D_H : 2 * D_H])
    n = np.tanh(gi[2 * D_H :] + r * gh[2 * D_H :])
    h_next = (1 - g) * n + g * h
    out = _mlp(w, "prior", h_next, last=False)
    return h_next, out[:D_Z], np.log1p(np.exp(out[D_Z:])) + 0.1


def reference_observe(w, x, theta):
    return _mlp(w, "decoder", np.concatenate([x, theta]), last=False)


# --------------------------------------------------------------------------------------------


@pytest.fixture
def weights(rng):
    return random_weights(rng)


@pytest.fixture
def point(rng):
    """One node's state, theta and input."""
    return rng.standard_normal(D_H + D_Z), np.array([0.3, 1.2]), rng.standard_normal(2)


def _theta(values):
    return dict(zip(PARAMETERS, (jnp.asarray(v) for v in values), strict=True))


class TestModel:
    def test_declarations(self, rng):
        model = make_rssm(rng)
        assert isinstance(model, hwbs.DiscreteModel)
        assert model.dt == 20.0
        assert model.state_vars == ("h0", "h1", "h2", "h3", "h4", "z0", "z1", "z2")
        assert model.n_state == D_H + D_Z
        assert model.input_ports == INPUTS
        assert model.output_ports == OUTPUTS
        assert dict(model.param_spec) == PARAMETERS
        assert model.additive_ports == {}
        assert model.stochastic
        assert not make_rssm(rng, sample=False).stochastic

    def test_step_mean_and_observe(self, weights, point, rtol):
        x, theta, u = point
        model = RSSM(
            weights,
            dt=20.0,
            input_ports=INPUTS,
            output_ports=OUTPUTS,
            parameters=PARAMETERS,
            sample=False,
        )
        h_next, mean, _ = reference_step(weights, x, theta, u)
        got = model.step(jnp.asarray(x), _theta(theta), jnp.asarray(u), None)
        np.testing.assert_allclose(got, np.concatenate([h_next, mean]), rtol=rtol, atol=rtol)
        np.testing.assert_allclose(
            model.observe(jnp.asarray(x), _theta(theta)),
            reference_observe(weights, x, theta),
            rtol=rtol,
            atol=rtol,
        )

    def test_sampling(self, weights, point):
        """h' is deterministic; z' is drawn about the prior mean with the prior's scale."""
        x, theta, u = point
        model = RSSM(
            weights, dt=20.0, input_ports=INPUTS, output_ports=OUTPUTS, parameters=PARAMETERS
        )
        n = 20000
        keys = jax.random.split(jax.random.key(1), n)
        draws = jax.vmap(lambda k: model.step(jnp.asarray(x), _theta(theta), jnp.asarray(u), k))(
            keys
        )
        draws = np.asarray(draws, dtype=np.float64)
        h_next, mean, sd = reference_step(weights, x, theta, u)
        np.testing.assert_allclose(draws[:, :D_H], np.broadcast_to(h_next, (n, D_H)), rtol=1e-5)
        z = draws[:, D_H:]
        np.testing.assert_array_less(np.abs(z.mean(axis=0) - mean), 4 * sd / np.sqrt(n))
        np.testing.assert_allclose(z.std(axis=0), sd, rtol=0.03)


class TestFile:
    def test_round_trip(self, rng, tmp_path, point):
        model = make_rssm(rng)
        path = tmp_path / "rssm_cortex.npz"
        model.save(path)
        loaded = RSSM.from_file(path)
        assert loaded.dt == model.dt
        assert loaded.input_ports == model.input_ports
        assert loaded.output_ports == model.output_ports
        assert dict(loaded.param_spec) == dict(model.param_spec)
        assert (loaded.activation, loaded.min_std, loaded.stochastic) == ("elu", 0.1, True)
        assert not RSSM.from_file(path, sample=False).stochastic

        x, theta, u = (jnp.asarray(v) for v in point)
        key = jax.random.key(2)
        np.testing.assert_array_equal(
            loaded.step(x, _theta(theta), u, key), model.step(x, _theta(theta), u, key)
        )
        np.testing.assert_array_equal(
            loaded.observe(x, _theta(theta)), model.observe(x, _theta(theta))
        )

    def test_a_parameter_without_default_is_required(self, rng, tmp_path):
        model = RSSM(
            random_weights(rng),
            dt=20.0,
            input_ports=INPUTS,
            output_ports=OUTPUTS,
            parameters={"excitability": ParamSpec(), "gain": ParamSpec(default=1.0)},
        )
        model.save(tmp_path / "m.npz")
        loaded = RSSM.from_file(tmp_path / "m.npz")
        assert loaded.param_spec["excitability"].default is None
        with pytest.raises(ConfigurationError, match=r"required parameter\(s\) \['excitability'\]"):
            hwbs.Subnetwork(loaded, name="cortex", size=2)

    def test_minimal_file(self, weights, tmp_path):
        """Metadata beyond dt and the ports is optional."""
        path = tmp_path / "m.npz"
        np.savez(
            path,
            dt=10.0,
            input_ports=np.array(INPUTS),
            output_ports=np.array(OUTPUTS),
            **_without_parameters(weights),
        )
        model = RSSM.from_file(path)
        assert model.param_spec == {}
        assert model.dt == 10.0

    def test_missing_entry(self, weights, tmp_path):
        path = tmp_path / "m.npz"
        np.savez(path, input_ports=np.array(INPUTS), output_ports=np.array(OUTPUTS), **weights)
        with pytest.raises(ConfigurationError, match=r"RSSM file '.*m\.npz': no 'dt' entry"):
            RSSM.from_file(path)


def _without_parameters(weights):
    """The weights of a model taking no theta: the columns for it dropped."""
    w = dict(weights)
    w["embed/W0"] = w["embed/W0"][:, : -len(PARAMETERS)]
    w["decoder/W0"] = w["decoder/W0"][:, : -len(PARAMETERS)]
    return w


def _edit(**changes):
    def apply(w):
        w = dict(w)
        for key, value in changes.items():
            if value is None:
                del w[key]
            else:
                w[key] = value(w)
        return w

    return apply


class TestValidation:
    @pytest.mark.parametrize(
        ("edit", "match"),
        [
            (_edit(**{"gru/W_ih": None}), r"missing weights \['gru/W_ih'\]"),
            (_edit(**{"prior/b1": None}), r"missing weights \['prior/b1'\]"),
            (_edit(**{"decoder/w0": lambda w: w["decoder/W0"]}), r"unknown entries \['decoder/w0'"),
            (
                _edit(**{"embed/W0": None, "embed/b0": None, "embed/W1": None, "embed/b1": None}),
                r"no embed layers",
            ),
            (
                _edit(**{"embed/W0": lambda w: w["embed/W0"][:, 1:]}),
                r"embed/W0 takes 6 inputs; expected d_z \+ inputs \+ parameters = 7",
            ),
            (
                _edit(**{"embed/W1": lambda w: w["embed/W1"][:, 1:]}),
                "embed/W1 takes 5 inputs, but embed/W0 gives 6",
            ),
            (_edit(**{"embed/b1": lambda w: w["embed/b1"][1:]}), r"embed/b1 has shape \(6,\)"),
            (
                _edit(
                    **{
                        "prior/W1": lambda w: w["prior/W1"][1:],
                        "prior/b1": lambda w: w["prior/b1"][1:],
                    }
                ),
                "the prior has 5 outputs; expected 2 d_z",
            ),
            (
                _edit(
                    **{
                        "decoder/W0": lambda w: w["decoder/W0"][1:],
                        "decoder/b0": lambda w: w["decoder/b0"][1:],
                    }
                ),
                "decoder gives 3 outputs; expected one per output port, 4",
            ),
            (
                _edit(**{"gru/W_ih": lambda w: w["gru/W_ih"][:, 1:]}),
                r"gru/W_ih has shape \(15, 6\); expected \(15, 7\)",
            ),
            (_edit(**{"gru/W_hh": lambda w: w["gru/W_hh"][1:]}), r"gru/W_hh has shape \(14, 5\)"),
        ],
    )
    def test_weights(self, weights, edit, match):
        with pytest.raises(ConfigurationError, match=match):
            RSSM(
                edit(weights),
                dt=20.0,
                input_ports=INPUTS,
                output_ports=OUTPUTS,
                parameters=PARAMETERS,
            )

    @pytest.mark.parametrize(
        ("kwargs", "match"),
        [
            ({"activation": "gelu"}, "unknown activation 'gelu'"),
            ({"min_std": -0.1}, "min_std must be non-negative"),
            ({"dt": 0.0}, "RSSM: dt must be positive"),
        ],
    )
    def test_settings(self, weights, kwargs, match):
        kwargs = {"dt": 20.0, **kwargs}
        with pytest.raises(ConfigurationError, match=match):
            RSSM(weights, input_ports=INPUTS, output_ports=OUTPUTS, parameters=PARAMETERS, **kwargs)

    def test_a_latent_state_takes_noise_by_name(self, rng):
        subnet = hwbs.Subnetwork(make_rssm(rng), name="cortex", size=2)
        subnet.set_state_noise("z0", sigma=0.01)
        with pytest.raises(ConfigurationError, match="does not enter its state equation"):
            subnet.set_state_noise("iL4E", sigma=0.01)

    def test_the_training_range_warns(self, rng):
        subnet = hwbs.Subnetwork(
            make_rssm(rng), name="cortex", size=3, parameters={"excitability": [0.0, 0.5, 1.5]}
        )
        with pytest.warns(ParameterRangeWarning, match=r"'excitability' lies outside .* \[2\]"):
            hwbs.Network([subnet]).configure()


def usage_sketch_network(model, n1=10, n2=2):
    """The network of docs/usage_sketch.py. The sketch's weights are placeholders, all ones;
    scaled down here, since a WC node exciting itself at weight one grows without bound."""
    u_prop = 3.0
    subnet1 = hwbs.Subnetwork(
        model, name="cortex", size=n1, parameters={"excitability": np.zeros(n1), "gain": 1.0}
    )
    subnet1.add_intra_connections(weights=np.ones((n1, n1)) / n1, source="L23E", target="iL4E")
    lengths = 10.0 + 50.0 * np.abs(np.subtract.outer(np.arange(n1), np.arange(n1)))
    subnet1.add_intra_connections(
        weights=np.ones((n1, n1)) / n1,
        source="L5E",
        target="iL3E",
        lengths=lengths,
        velocity=u_prop,
    )
    subnet1.set_post("iL4E", "tanh")
    subnet1.set_input_noise("iL4E", sigma=0.001)
    subnet1.set_state_noise("z0", sigma=0.01)
    subnet1.set_monitors(
        monitors.TemporalAverage(["L23E", "L4E"], dt=100.0, reduce_ports="none"),
        monitors.Bold(["L23E", "L4E", "L5E"], reduce_ports="mean", dt=2000.0),
        monitors.TemporalAverage(
            ["L23E", "L4E", "L5E"],
            reduce_ports=[1.0, 1.0, 0.5],
            dt=100.0,
            window=200.0,
            align="center",
        ),
    )
    subnet2 = hwbs.Subnetwork(
        WilsonCowan(), name="thalamus", size=n2, method="heun_stochastic", dt=0.5
    )
    subnet2.add_intra_connections(weights=np.full((n2, n2), 0.05), source="e", target="e")
    subnet2.set_state_noise("e", sigma=0.1)
    subnet2.set_monitors(monitors.TemporalAverage("e", dt=100.0))
    net = hwbs.Network([subnet1, subnet2])
    net.connect(
        source=(subnet1, "L23E"),
        target=(subnet2, "e"),
        weights=np.full((n2, n1), 0.1 / n1),
        bridge="linear",
    )
    net.connect(
        source=(subnet2, "e"),
        target=(subnet1, "iL4E"),
        weights=np.full((n1, n2), 0.1),
        bridge="mean",
    )
    return net


class TestNetwork:
    def test_usage_sketch(self, rng):
        model = make_rssm(rng)
        net = usage_sketch_network(model)
        init = {
            "cortex": np.zeros((10, model.n_state)),
            "thalamus": np.zeros((2, WilsonCowan().n_state)),
        }
        res = net.simulate(init=init, T=4000.0, warmup=200.0)
        assert res["cortex"][0].data.shape == (40, 10, 2)
        assert res["cortex"][1].data.shape == (2, 10, 1)  # BOLD at TR = 2 s
        assert res["cortex"][2].data.shape == (40, 10, 1)
        assert res["thalamus"][0].data.shape == (40, 2, 1)
        np.testing.assert_array_equal(res["cortex"][1].time, [2000.0, 4000.0])
        np.testing.assert_array_equal(res["cortex"][2].time, np.arange(1, 41) * 100.0 - 80.0)
        for name in ("cortex", "thalamus"):
            for series in res[name]:
                assert np.all(np.isfinite(series.data))

    def test_warmup_forgets_the_latent_init(self, rng):
        """For a trained model the practical initial condition is a warm-up from anywhere: two
        different latent states, driven by the same noise, end up in the same one."""
        model = make_rssm(rng)
        subnet = hwbs.Subnetwork(model, name="cortex", size=4)
        subnet.add_intra_connections(weights=np.full((4, 4), 0.2), source="L23E", target="iL4E")
        subnet.set_input_noise("iL4E", sigma=0.1)
        subnet.set_monitors(monitors.Raw(list(OUTPUTS)))
        net = hwbs.Network([subnet])
        far = 3.0 * rng.standard_normal((4, model.n_state))
        start = net.simulate(init={"cortex": "zeros"}, T=20.0, key=5)
        other = net.simulate(init={"cortex": far}, T=20.0, key=5)
        assert np.abs(start["cortex"][0].data - other["cortex"][0].data).max() > 0.1

        one = net.simulate(init={"cortex": "zeros"}, T=200.0, warmup=2000.0, key=5)
        two = net.simulate(init={"cortex": far}, T=200.0, warmup=2000.0, key=5)
        np.testing.assert_allclose(one["cortex"][0].data, two["cortex"][0].data, atol=1e-6)
        assert np.std(np.asarray(one["cortex"][0].data), axis=0).min() > 0  # still noisy
