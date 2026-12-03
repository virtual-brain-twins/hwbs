"""The smallest complete trained-model file, and its check against hwbs.

Included in trained-model-format.md (§7 and Appendix A) and run by tests/test_trained.py, so
that what the page shows is a file hwbs reads.
"""

# --8<-- [start:write]
import json

import numpy as np

# A deterministic_rnn with two state variables, one input `u`, one parameter `g`, and one
# observable `y`, read from the first state variable. The cell is a residual_mlp of one layer.
d_x, d_I, d_theta = 2, 1, 1
rng = np.random.default_rng(0)

arrays = {
    "cell/W0": 0.5 * rng.standard_normal((d_x, d_x + d_I + d_theta)),  # (out, in), in = [x, v]
    "cell/b0": np.zeros(d_x),
    "cell/alpha": np.full(d_x, 0.1),
    "input_scaling/mu": np.array([0.0]),
    "input_scaling/sd": np.array([2.0]),
    "parameter_scaling/mu": np.array([1.0]),
    "parameter_scaling/sd": np.array([0.5]),
    "observable_scaling/mu": np.array([-60.0]),
    "observable_scaling/sd": np.array([10.0]),
}

meta = {
    "format": "hwbs-trained-model",
    "version": "0.1",
    "model": "deterministic_rnn",
    "dt": 1.0,
    "observables": [{"name": "y", "units": "mV"}],
    "inputs": [{"name": "u"}],
    "parameters": [{"name": "g", "min": 0.0, "max": 2.0}],
    "architecture": {
        "activation": "tanh",
        "observable_transform": ["identity"],
        "cell": {"type": "residual_mlp", "with_tanh": False},
        "observation": {"type": "identity"},
    },
}


# The reference rollout (§7), computed by the producer's own implementation of F and g.
def scaled(z, group):
    return (z - arrays[f"{group}_scaling/mu"]) / arrays[f"{group}_scaling/sd"]


def step(x, theta, inputs):  # F, for a deterministic_rnn with a residual_mlp cell (§5.3, §5.4)
    v = np.concatenate([scaled(inputs, "input"), scaled(theta, "parameter")], axis=-1)
    mlp = np.concatenate([x, v], axis=-1) @ arrays["cell/W0"].T + arrays["cell/b0"]
    return x + arrays["cell/alpha"] * mlp


def observe(x):  # g: the identity observation and output map (§5.2, §5.4)
    return arrays["observable_scaling/mu"] + arrays["observable_scaling/sd"] * x[..., :1]


n, K = 3, 20
x0 = rng.uniform(-1.0, 1.0, (n, d_x))
theta = rng.uniform(0.0, 2.0, (n, d_theta))
inputs = rng.standard_normal((K, n, d_I))
xs = [x0]
for k in range(K):
    xs.append(step(xs[-1], theta, inputs[k]))
x = np.stack(xs)

arrays |= {
    "reference/x0": x0,
    "reference/theta": theta,
    "reference/inputs": inputs,
    "reference/x": x,
    "reference/y": observe(x),
}

np.savez("minimal.npz", meta=np.array(json.dumps(meta)), **arrays)
# --8<-- [end:write]

# --8<-- [start:check]
import jax
import numpy as np

import hwbs.models.ann

model = hwbs.models.ann.load("minimal.npz")  # validates the file (§6)
ref = model.reference

# The model's step and observe are written for one node; vmap runs the n nodes of the rollout.
theta = {name: ref["theta"][:, k] for k, name in enumerate(model.param_spec)}
step = jax.vmap(lambda x, theta, u: model.step(x, theta, u, None))  # an rssm: ref["epsilon"][k]
observe = jax.vmap(model.observe)

xs = [ref["x0"]]
for u in ref["inputs"]:
    xs.append(step(xs[-1], theta, u))
x = np.stack(xs)
y = np.stack([observe(x_k, theta) for x_k in x])

# At JAX's default float32, the match is to its precision; with float64, to round-off.
np.testing.assert_allclose(x, ref["x"], rtol=1e-4, atol=1e-5)
np.testing.assert_allclose(y, ref["y"], rtol=1e-4, atol=1e-4)
# --8<-- [end:check]
