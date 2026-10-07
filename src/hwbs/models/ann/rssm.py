"""Recurrent state-space model: a trained, discrete-time model with a latent state.

**Provisional.** The architecture is the Dreamer-style RSSM (Hafner et al., 2019), run on its
prior -- there are no observations to condition on during a simulation. It will be refined once
the training code upstream settles; the file layout below is what that code exports to.

The latent state is `x = [h, z]`: a deterministic recurrent part `h` of size `d_h` and a
stochastic part `z` of size `d_z`, named `h0 ..` and `z0 ..` as state variables. One step is

    e  = embed([z, u, theta])                       every layer followed by the activation
    h' = GRUCell(h, e)                              PyTorch's convention, below
    mu, s = split(prior(h'))                        the last layer linear
    z' = mu + (softplus(s) + min_std) eta           eta standard normal; z' = mu unsampled

and the observation function is `y = decoder([h, z, theta])`, its last layer linear. `theta` is
the vector of the model's static inputs in the order of `parameters` (modeling.md: for a trained
model, theta is not the weights). A dense layer is `W v + b` with `W` of shape `(out, in)`, and
the GRU cell is PyTorch's, its gates stacked `[r, z, n]` along the rows:

    r  = sigmoid(W_ir e + b_ir + W_hr h + b_hr)
    g  = sigmoid(W_iz e + b_iz + W_hz h + b_hz)
    n  = tanh(W_in e + b_in + r * (W_hn h + b_hn))
    h' = (1 - g) n + g h

**The file** is an `.npz` holding, by key:

| key | content |
| --- | --- |
| `dt` | the training sampling interval, ms |
| `input_ports`, `output_ports` | port names, 1-D string arrays |
| `parameters` | names of the static inputs theta, 1-D string array; optional |
| `parameter_defaults` | `(d_theta,)` floats, NaN where a value is required; optional |
| `parameter_ranges` | `(d_theta, 2)` floats, the range trained on; optional, unbounded |
| `activation` | `'elu'` (default), `'tanh'`, `'relu'` or `'silu'` |
| `min_std` | the floor of the prior's standard deviation; default 0.1 |
| `embed/W0`, `embed/b0`, `embed/W1`, ... | the input layers, in order |
| `gru/W_ih`, `gru/W_hh`, `gru/b_ih`, `gru/b_hh` | `(3 d_h, d_e)`, `(3 d_h, d_h)`, `(3 d_h,)` |
| `prior/W0`, `prior/b0`, ... | ending in `2 d_z` outputs, the mean and then `s` |
| `decoder/W0`, `decoder/b0`, ... | ending in one output per output port |

The sizes `d_h`, `d_z` and `d_e` follow from the weights, which must chain.
"""

import math
from collections.abc import Callable, Mapping, Sequence
from fractions import Fraction
from os import PathLike
from types import MappingProxyType

import jax
import jax.numpy as jnp
import numpy as np
from jax import lax

from hwbs.errors import ConfigurationError
from hwbs.models.base import DiscreteModel, ParamSpec
from hwbs.timegrid import as_time
from hwbs.typing import Array, ArrayLike, Key, Theta, Time

ACTIVATIONS: Mapping[str, Callable[[Array], Array]] = MappingProxyType(
    {"elu": jax.nn.elu, "tanh": jnp.tanh, "relu": jax.nn.relu, "silu": jax.nn.silu}
)

_GRU = ("W_ih", "W_hh", "b_ih", "b_hh")
_METADATA = (
    "dt",
    "input_ports",
    "output_ports",
    "parameters",
    "parameter_defaults",
    "parameter_ranges",
    "activation",
    "min_std",
)

type Layers = tuple[tuple[np.ndarray, np.ndarray], ...]


class RSSM(DiscreteModel):
    """A Dreamer-style recurrent state-space model; see the module docstring for its equations
    and its file layout. Usually loaded with `RSSM.from_file`.

    `weights` maps the weight keys of the file layout to arrays. `parameters` declares theta,
    in the order the network takes it. `sample=False` runs the prior on its mean, making the
    model deterministic.
    """

    additive_ports: Mapping[str, str] = MappingProxyType({})  # the state is latent

    def __init__(
        self,
        weights: Mapping[str, ArrayLike],
        *,
        dt: Time,
        input_ports: Sequence[str],
        output_ports: Sequence[str],
        parameters: Mapping[str, ParamSpec] | None = None,
        activation: str = "elu",
        min_std: float = 0.1,
        sample: bool = True,
        where: str = "RSSM",
    ) -> None:
        self._dt: Fraction = as_time(dt, f"{where}: dt")
        self.input_ports = tuple(str(p) for p in input_ports)
        self.output_ports = tuple(str(p) for p in output_ports)
        self.param_spec = MappingProxyType(dict(parameters or {}))
        if activation not in ACTIVATIONS:
            raise ConfigurationError(
                f"{where}: unknown activation '{activation}'; available are {sorted(ACTIVATIONS)}"
            )
        self.activation = activation
        if not (math.isfinite(min_std) and min_std >= 0):
            raise ConfigurationError(f"{where}: min_std must be non-negative, got {min_std}")
        self.min_std = float(min_std)
        self.stochastic = bool(sample)

        arrays = {name: _frozen(value) for name, value in weights.items()}
        self.embed = _layers(arrays, "embed", where)
        self.prior = _layers(arrays, "prior", where)
        self.decoder = _layers(arrays, "decoder", where)
        missing = [f"gru/{name}" for name in _GRU if f"gru/{name}" not in arrays]
        if missing:
            raise ConfigurationError(f"{where}: missing weights {missing}")
        self.gru = tuple(arrays[f"gru/{name}"] for name in _GRU)
        known = {f"gru/{name}" for name in _GRU} | {
            f"{group}/{p}{k}"
            for group, layers in (
                ("embed", self.embed),
                ("prior", self.prior),
                ("decoder", self.decoder),
            )
            for k in range(len(layers))
            for p in "Wb"
        }
        # A misspelt key would otherwise be dropped silently, and a layer with it.
        unknown = sorted(set(arrays) - known)
        if unknown:
            raise ConfigurationError(f"{where}: unknown entries {unknown}")

        self.d_h, self.d_z = self._check_shapes(where)
        self.state_vars = tuple(f"h{k}" for k in range(self.d_h)) + tuple(
            f"z{k}" for k in range(self.d_z)
        )

    @property
    def dt(self) -> float:
        """The training sampling interval in ms, fixed by the weights. Held exactly by the
        subnetwork; this is its nearest float."""
        return float(self._dt)

    def _check_shapes(self, where: str) -> tuple[int, int]:
        W_ih, W_hh, b_ih, b_hh = self.gru
        if W_hh.ndim != 2 or W_hh.shape[0] != 3 * W_hh.shape[1]:
            raise ConfigurationError(
                f"{where}: gru/W_hh has shape {W_hh.shape}; expected (3 d_h, d_h)"
            )
        d_h = W_hh.shape[1]
        d_e = self.embed[-1][0].shape[0]
        for name, array, shape in (
            ("W_ih", W_ih, (3 * d_h, d_e)),
            ("b_ih", b_ih, (3 * d_h,)),
            ("b_hh", b_hh, (3 * d_h,)),
        ):
            if array.shape != shape:
                raise ConfigurationError(
                    f"{where}: gru/{name} has shape {array.shape}; expected {shape}, from "
                    f"d_h = {d_h} and the embedding's {d_e} outputs"
                )
        n_out = self.prior[-1][0].shape[0]
        if n_out % 2:
            raise ConfigurationError(
                f"{where}: the prior has {n_out} outputs; expected 2 d_z, a mean and a scale"
            )
        d_z = n_out // 2
        d_theta = len(self.param_spec)
        _check_io(
            self.embed,
            d_z + len(self.input_ports) + d_theta,
            None,
            "embed",
            where,
            "d_z + inputs + parameters",
        )
        _check_io(self.prior, d_h, None, "prior", where, "d_h")
        _check_io(
            self.decoder,
            d_h + d_z + d_theta,
            len(self.output_ports),
            "decoder",
            where,
            "d_h + d_z + parameters",
        )
        return d_h, d_z

    @classmethod
    def from_file(cls, path: str | PathLike[str], *, sample: bool = True) -> "RSSM":
        """Load the weights and metadata a training run exported (module docstring)."""
        where = f"RSSM file '{path}'"
        with np.load(path, allow_pickle=False) as data:
            contents = {name: data[name] for name in data.files}
        for name in ("dt", "input_ports", "output_ports"):
            if name not in contents:
                raise ConfigurationError(f"{where}: no '{name}' entry")
        names = [str(n) for n in contents.get("parameters", np.array([], dtype=str))]
        defaults = contents.get("parameter_defaults", np.full(len(names), np.nan))
        ranges = contents.get("parameter_ranges", np.tile([-math.inf, math.inf], (len(names), 1)))
        if defaults.shape != (len(names),) or ranges.shape != (len(names), 2):
            raise ConfigurationError(
                f"{where}: parameter_defaults has shape {defaults.shape} and parameter_ranges "
                f"{ranges.shape}, for {len(names)} parameters"
            )
        parameters = {
            name: ParamSpec(
                default=None if np.isnan(default) else float(default),
                range=(float(lo), float(hi)),
            )
            for name, default, (lo, hi) in zip(names, defaults, ranges, strict=True)
        }
        return cls(
            {name: value for name, value in contents.items() if name not in _METADATA},
            dt=float(contents["dt"]),
            input_ports=[str(p) for p in contents["input_ports"]],
            output_ports=[str(p) for p in contents["output_ports"]],
            parameters=parameters,
            activation=str(contents.get("activation", "elu")),
            min_std=float(contents.get("min_std", 0.1)),
            sample=sample,
            where=where,
        )

    def save(self, path: str | PathLike[str]) -> None:
        """Write the model in the layout `from_file` reads."""
        specs = list(self.param_spec.values())
        arrays: dict[str, np.ndarray] = {
            "dt": np.asarray(self.dt),
            "input_ports": np.asarray(self.input_ports, dtype=str),
            "output_ports": np.asarray(self.output_ports, dtype=str),
            "parameters": np.asarray(list(self.param_spec), dtype=str),
            "parameter_defaults": np.asarray(
                [np.nan if p.default is None else p.default for p in specs], dtype=np.float64
            ),
            "parameter_ranges": np.asarray([p.range for p in specs], dtype=np.float64).reshape(
                len(specs), 2
            ),
            "activation": np.asarray(self.activation),
            "min_std": np.asarray(self.min_std),
        }
        for name, array in zip(_GRU, self.gru, strict=True):
            arrays[f"gru/{name}"] = array
        for group in ("embed", "prior", "decoder"):
            for k, (W, b) in enumerate(getattr(self, group)):
                arrays[f"{group}/W{k}"] = W
                arrays[f"{group}/b{k}"] = b
        np.savez(path, **arrays)  # type: ignore[arg-type]

    def step(self, x: Array, theta: Theta, u: Array, key: Key | None) -> Array:
        h, z = x[: self.d_h], x[self.d_h :]
        act = ACTIVATIONS[self.activation]
        e = _mlp(self.embed, jnp.concatenate([z, u, self._theta(theta, x)]), act, last=True)
        h_next = _gru(self.gru, h, e)
        out = _mlp(self.prior, h_next, act, last=False)
        mean, scale = out[: self.d_z], out[self.d_z :]
        if key is None:
            z_next = mean
        else:
            sd = jax.nn.softplus(scale) + self.min_std
            z_next = mean + sd * jax.random.normal(key, mean.shape, mean.dtype)
        return jnp.concatenate([h_next, z_next])

    def observe(self, x: Array, theta: Theta) -> Array:
        act = ACTIVATIONS[self.activation]
        return _mlp(self.decoder, jnp.concatenate([x, self._theta(theta, x)]), act, last=False)

    def _theta(self, theta: Theta, like: Array) -> Array:
        if not self.param_spec:
            return jnp.zeros((0,), dtype=like.dtype)
        return jnp.stack([jnp.asarray(theta[name], dtype=like.dtype) for name in self.param_spec])

    def __repr__(self) -> str:
        return (
            f"RSSM(dt={self.dt}, d_h={self.d_h}, d_z={self.d_z}, "
            f"inputs={list(self.input_ports)}, outputs={list(self.output_ports)})"
        )


def _frozen(value: ArrayLike) -> np.ndarray:
    array = np.array(value, dtype=np.float64)
    array.flags.writeable = False
    return array


def _layers(arrays: Mapping[str, np.ndarray], group: str, where: str) -> Layers:
    """The dense layers `group/W0, group/b0, group/W1, ...`, checked to chain."""
    layers = []
    while f"{group}/W{len(layers)}" in arrays:
        k = len(layers)
        W = arrays[f"{group}/W{k}"]
        if f"{group}/b{k}" not in arrays:
            raise ConfigurationError(f"{where}: missing weights ['{group}/b{k}']")
        b = arrays[f"{group}/b{k}"]
        if W.ndim != 2:
            raise ConfigurationError(f"{where}: {group}/W{k} has shape {W.shape}; expected 2-D")
        if b.shape != (W.shape[0],):
            raise ConfigurationError(
                f"{where}: {group}/b{k} has shape {b.shape}; expected ({W.shape[0]},)"
            )
        if layers and W.shape[1] != layers[-1][0].shape[0]:
            raise ConfigurationError(
                f"{where}: {group}/W{k} takes {W.shape[1]} inputs, but {group}/W{k - 1} gives "
                f"{layers[-1][0].shape[0]}"
            )
        layers.append((W, b))
    if not layers:
        raise ConfigurationError(f"{where}: no {group} layers ({group}/W0, {group}/b0, ...)")
    return tuple(layers)


def _check_io(
    layers: Layers, n_in: int, n_out: int | None, group: str, where: str, what: str
) -> None:
    got = layers[0][0].shape[1]
    if got != n_in:
        raise ConfigurationError(
            f"{where}: {group}/W0 takes {got} inputs; expected {what} = {n_in}"
        )
    if n_out is not None and layers[-1][0].shape[0] != n_out:
        raise ConfigurationError(
            f"{where}: {group} gives {layers[-1][0].shape[0]} outputs; expected one per output "
            f"port, {n_out}"
        )


def _dense(W: np.ndarray, b: np.ndarray, v: Array) -> Array:
    # HIGHEST keeps a float32 matvec out of TF32 on GPUs that would otherwise use it.
    return jnp.matmul(jnp.asarray(W, v.dtype), v, precision=lax.Precision.HIGHEST) + jnp.asarray(
        b, v.dtype
    )


def _mlp(layers: Layers, v: Array, act: Callable[[Array], Array], *, last: bool) -> Array:
    """Dense layers, each followed by `act` -- the last one too only if `last`."""
    for k, (W, b) in enumerate(layers):
        v = _dense(W, b, v)
        if last or k < len(layers) - 1:
            v = act(v)
    return v


def _gru(weights: tuple[np.ndarray, ...], h: Array, e: Array) -> Array:
    W_ih, W_hh, b_ih, b_hh = weights
    gi = _dense(W_ih, b_ih, e)
    gh = _dense(W_hh, b_hh, h)
    d = h.shape[0]
    r = jax.nn.sigmoid(gi[:d] + gh[:d])
    g = jax.nn.sigmoid(gi[d : 2 * d] + gh[d : 2 * d])
    n = jnp.tanh(gi[2 * d :] + r * gh[2 * d :])
    return (1 - g) * n + g * h
