# Trained-model file format

**Normative** for the trained-model files hwbs reads. This document specifies format version 1.
It supersedes the provisional `.npz` layout in the docstring of `models/ann/rssm.py`.

hwbs owns this format. A training package that wants its models simulated in hwbs exports to it.
`ndsr` is the first such producer; Appendix A maps its models onto the format. Notation follows
`modeling.md`. Symbols that are local to this document are listed in §5.1.

---

## 1. Scope

A file holds the **generative part** of one trained discrete-time model, and nothing else: the
step function $F$, the observation function $g$, the scaling between physical units and the
network's own, the names of the ports and parameters, and the time step $\Delta$. It does not
hold inference machinery (encoders, initial-state maps), training state or the training data.

With the file alone, a reader can evaluate

$$
x_{k+1} = F(x_k, \theta, I_k; \varepsilon_k), \qquad y_k = g(x_k, \theta),
$$

where $I$, $\theta$ and $y$ are in physical units, the units of the training data. The model's
own randomness is in $\varepsilon_k$, a vector of independent standard normals. $F$ is a
deterministic function of its arguments, so a step can be reproduced exactly given
$\varepsilon_k$, and $\varepsilon_k$ can be drawn by whoever runs the model. For a deterministic
model, $\varepsilon$ is empty. This is the randomness internal to a probabilistic $F$ of
`modeling.md`. The state and input noise of `modeling.md` are added by the simulator on top, and
are not part of the file.

A model type fixes the structure: how the state, inputs, noise and observation relate. Within
a type, the **cell**, the recurrent map at the core of $F$, is chosen from the cells of §5.3.
Two model types are defined in v1:

| `model` | Description | Cells | Stochastic |
| --- | --- | --- | --- |
| `deterministic_rnn` | The cell updates the whole state, without noise | `residual_mlp`, `lpv`, `gru` | no |
| `rssm` | Recurrent state-space model: a deterministic recurrent state and a Gaussian latent, run on its prior | `gru`, `lstm` | yes |

## 2. Container

A file is a NumPy `.npz` archive (`np.savez` or `np.savez_compressed`) that `np.load` reads with
`allow_pickle=False`.

- **`meta`** holds a 0-d unicode array containing one JSON document, the metadata of §3.
- **Every other entry is an array** of the model: weights, plus a few fixed constants. Arrays are
  float32 or float64; the reader casts them to its own precision. Their keys are fixed by the
  model type and cell (§5), not by the producer's internal module names.
- **`reference/…` entries**, optionally, hold a reference rollout (§7).

Sizes that the arrays already determine (hidden widths, state sizes, the rank of a
factorization) are not repeated in `meta`. The reader infers them from the arrays and checks
that they are consistent.

## 3. Metadata

The JSON object `meta` has the following members:

| Member | Type | Required | Content |
| --- | --- | --- | --- |
| `format` | string | yes | Always `"hwbs-trained-model"`. |
| `version` | integer | yes | Format version, `1` for this document (§9). |
| `model` | string | yes | Model type: `"deterministic_rnn"` or `"rssm"`. |
| `dt` | number | yes | $\Delta$, the training sampling interval, in ms. Positive. |
| `observables` | array of columns | yes | One per output port, in output order (§4). Non-empty. |
| `inputs` | array of columns | yes | One per input port, in input order. May be empty. |
| `parameters` | array of columns | yes | One per entry of $\theta$, in order. May be empty. |
| `architecture` | object | yes | Model-specific (§5). |
| `provenance` | object | no | Free-form record of where the model came from (§8). |

No other members are allowed. A reader rejects unknown members, so that a misspelt name raises
an error instead of being ignored.

The reader takes `dt` as the decimal it is written as, $\Delta$ = `Fraction(str(dt))`, as hwbs
does for every user-supplied float. A producer writes the shortest decimal of the intended
value: `20.0`, not `20.000000000000004`.

## 4. Columns

Each entry of `observables`, `inputs` and `parameters` is a **column**: one named scalar
quantity, described in physical units. Columns are the model's interface. How a quantity maps
to the network's own units is part of $F$ and $g$, and is given with them (§5.2).

| Member | Type | In | Required | Content |
| --- | --- | --- | --- | --- |
| `name` | string | all | yes | Port or parameter name. Non-empty, unique within its group. |
| `min`, `max` | number | inputs, parameters | no | Range of the quantity in the training data, `min <= max`. |
| `units` | string | all | no | Physical units, for display only. |

`min` and `max` of a parameter describe the range the model was trained on; outside it, the
model extrapolates. Parameters have no default: every entry of $\theta$ must be given.

## 5. Architectures

`architecture` has the following members. Each is specified in the subsection given.

| Member | Type | Model types | Required | Content |
| --- | --- | --- | --- | --- |
| `activation` | string | all | yes | The nonlinearity of every MLP (§5.1) |
| `observable_transform` | array of strings | all | yes | One transform per observable (§5.2) |
| `cell` | object | all | yes | The cell and its options (§5.3) |
| `observation` | object | `deterministic_rnn` | yes | The observation network (§5.4) |

In both model types, $\theta$ enters $F$ only: $g$ does not depend on it.

### 5.1 Building blocks and local notation

These symbols are local to this document:

| Symbol | Meaning |
| --- | --- |
| $v$ | the cell input, a concatenation given per model type |
| $o$ | the network's observable vector, before the output map of §5.2 |
| $h$, $s$ | the deterministic and the stochastic part of the RSSM's state (§5.5) |
| $c$ | the cell state of an LSTM cell |
| $d_h$, $d_s$ | the sizes of $h$ and $s$ |
| $d_v$ | the size of $v$ |
| $R$ | the rank of the low-rank part of an `lpv` cell |
| $\varepsilon$ | the standard normals that drive a probabilistic $F$, $d_s$ of them per step. Distinct from the $\eta$ of `modeling.md`, the state noise the simulator adds |

- **Dense layer.** $\mathrm{Dense}(v) = W v + b$, where `W` has shape `(out, in)` and `b` has
  shape `(out,)`.
- **MLP.** Under a prefix `P`, an MLP is the dense layers `P/W0, P/b0, P/W1, P/b1, …, P/W{L-1},
  P/b{L-1}`, with $L \ge 1$. Each layer is followed by `architecture.activation`, except the
  last. The layers must chain: `P/W{l}` takes as many inputs as `P/W{l-1}` gives outputs. The
  hidden widths are those of the arrays. With $L = 1$, the MLP is affine.
- **`activation`** is one of `"relu"`, `"tanh"`, `"elu"`, `"silu"`.

### 5.2 Scaling

Every model type has the same fixed maps between physical units and the network's units: one at
the start of $F$ for the inputs and parameters, and one at the end of $g$ for the observables.
Their arrays are

| Key | Shape |
| --- | --- |
| `input_scaling/mu`, `input_scaling/sd` | `(d_I,)` |
| `parameter_scaling/mu`, `parameter_scaling/sd` | `(d_θ,)` |
| `observable_scaling/mu`, `observable_scaling/sd` | `(d_y,)` |

in the order of the columns of `inputs`, `parameters` and `observables`. They are present even
when a group is empty, with shape `(0,)`. Every entry of an `sd` is positive.

**Inputs and parameters** enter the network z-scored, elementwise:

$$
\tilde I = (I - \mathtt{mu}) / \mathtt{sd}, \qquad
\tilde\theta = (\theta - \mathtt{mu}) / \mathtt{sd},
$$

with `input_scaling` and `parameter_scaling` respectively.

**Output map.** The network produces the vector $o \in \mathbb{R}^{d_y}$. The observables in
physical units are

$$
y = T(\mathtt{mu} + \mathtt{sd} \odot o),
$$

with `observable_scaling`. $T$ acts elementwise, each component with its own transform, named
by the corresponding entry of `architecture.observable_transform`, a list of $d_y$ strings:

| Transform | Component of $T$ |
| --- | --- |
| `"identity"` | $u \mapsto u$ |
| `"exp"` | $u \mapsto \exp(u)$ |

`"exp"` gives a positive observable, such as the intensity of count data: an expected count per
unit of exposure, like a population firing rate. Its `mu` and `sd` then scale the logarithm of
the observable. The format describes intensities only; sampling counts from them is not part
of $g$.

### 5.3 Cells

A cell maps the cell input $v$ and a recurrent state $x \in \mathbb{R}^{d_x}$ to the next
recurrent state, $x' = \mathrm{cell}(v, x)$; the LSTM cell also carries a cell state $c$. In
this section, $x$ and $d_x$ stand for whatever state the cell updates. In a
`deterministic_rnn` that is the whole state (§5.4). An `rssm` applies the cell to $h$ alone,
so there $x$ and $d_x$ read $h$ and $d_h$ (§5.5).

`architecture.cell` is an object. Its member `type` selects the cell, and the cell's other
members, if any, are listed below. A cell's arrays are under the prefix `cell`.

| `cell.type` | Update | $d_x$ from | Model types |
| --- | --- | --- | --- |
| `residual_mlp` | residual step of an MLP | `cell/alpha` | `deterministic_rnn` |
| `lpv` | linear parameter-varying | `cell/b_diag` | `deterministic_rnn` |
| `gru` | gated recurrent unit | `cell/W_hh` | `deterministic_rnn`, `rssm` |
| `lstm` | long short-term memory | `cell/W_hh` | `rssm` |

- **`residual_mlp`**: the state moves by a scaled MLP of the state and the input. Its arrays
  are an MLP with prefix `cell`, which takes $d_x + d_v$ inputs and gives $d_x$ outputs, and
  `cell/alpha` of shape `(d_x,)`, a per-variable scaling of the update. `cell.with_tanh`
  (boolean, required) applies the last line:
  ```
  x' = x + alpha ⊙ MLP_cell([x, v])
  x' = tanh(x')                                 only if with_tanh
  ```
- **`lpv`**: a linear parameter-varying update, linear in $x$ with coefficients that depend on
  $v$. The matrix is diagonal plus rank $R$, and the offset comes from an MLP. Its arrays are
  `cell/W_diag` of shape `(d_x, d_v)`, `cell/b_diag` of shape `(d_x,)`, `cell/W_u` and
  `cell/W_v` of shape `(d_x R, d_v)`, `cell/b_u` and `cell/b_v` of shape `(d_x R,)`, and an MLP
  with prefix `cell/offset`, which takes $d_v$ inputs and gives $d_x$ outputs. $R$ is the
  number of rows of `cell/W_u` divided by $d_x$. The reshape is row-major: entry
  (row, column) of $U$ is element row · $R$ + column of `W_u v + b_u`.
  ```
  A  = diag(W_diag v + b_diag) + U Vᵀ,   U = reshape(W_u v + b_u, (d_x, R)),  V likewise
  x' = x + A x + MLP_offset(v)
  ```
- **`gru`**: arrays `cell/W_ih` of shape `(3 d_x, d_v)`, `cell/W_hh` of shape `(3 d_x, d_x)`,
  and `cell/b_ih`, `cell/b_hh` of shape `(3 d_x,)`. Their rows are stacked in three blocks of
  $d_x$: reset, update, candidate (PyTorch's `[r, z, n]`). Below, `W_ir`, `W_iq`, `W_ia` are
  the three blocks of `W_ih`, in that order, and likewise for `W_hh`, `b_ih` and `b_hh`:
  ```
  r  = sigmoid(W_ir v + b_ir + W_hr x + b_hr)
  q  = sigmoid(W_iq v + b_iq + W_hq x + b_hq)
  a  = tanh(W_ia v + b_ia + r ⊙ (W_ha x + b_ha))
  x' = (1 − q) ⊙ a + q ⊙ x
  ```
- **`lstm`**: the same four arrays, with `4 d_x` rows stacked in four blocks: input, forget,
  cell candidate, output (PyTorch's `[i, f, g, o]`), named in the equations as for `gru`:
  ```
  i  = sigmoid(W_ii v + b_ii + W_hi x + b_hi)
  f  = sigmoid(W_if v + b_if + W_hf x + b_hf)
  a  = tanh(W_ia v + b_ia + W_ha x + b_ha)
  o  = sigmoid(W_io v + b_io + W_ho x + b_ho)
  c' = f ⊙ c + i ⊙ a
  x' = o ⊙ tanh(c')
  ```

The gate names in the GRU and LSTM equations ($r$, $q$, $a$, $i$, $f$, $o$) are local to those
two code blocks. `gru` and `lstm` follow PyTorch's conventions, so weights trained with
`torch.nn.GRUCell` or `torch.nn.LSTMCell` export by copying. The array names keep PyTorch's
too: the `h` in `W_ih`, `W_hh` and the block names means "hidden", not the symbol $h$. None of
the cells has members other than `type`, except `residual_mlp`.

### 5.4 `deterministic_rnn`

A deterministic recurrent network: the cell updates the whole state. The cell input is the
scaled inputs followed by the scaled parameters, $v = [\tilde I, \tilde\theta]$, so
$d_v = d_I + d_\theta$. One step is

$$
x_{k+1} = \mathrm{cell}(v_k, x_k).
$$

The cell is `residual_mlp`, `lpv` or `gru`. $\varepsilon$ is empty.

```json
"architecture": {
  "activation": "relu",
  "cell": {"type": "residual_mlp", "with_tanh": true},
  "observation": {"type": "mlp", "readout": [0, 1, 2, 3, 4, 5, 6, 7]},
  "observable_transform": ["identity", "identity", "exp"]
}
```

**Observation function.** $g$ is the output map of §5.2 applied to $o$, where $o$ is selected by
`observation.type`:

- **`identity`**: $o$ is the first $d_y$ state variables, which requires $d_y \le d_x$. There
  are no arrays.
- **`mlp`**: $o = \mathrm{MLP}(x_R)$, with prefix `observation`. $x_R$ is $x$ at the indices
  `observation.readout`: a non-empty list of distinct indices in $[0, d_x)$, in the order
  `observation/W0` takes them. The last layer gives $d_y$ outputs.

### 5.5 `rssm`

A recurrent state-space model in the form of Hafner et al., *Learning Latent Dynamics for
Planning from Pixels* (ICML 2019), run on its prior: there are no observations to condition on
during a simulation. The state has a deterministic part $h$ and a stochastic part $s$:
$x = [h, s]$ for a GRU cell, or $x = [h, c, s]$ for an LSTM cell, in that order, so
$d_x = d_h + d_s$ or $2 d_h + d_s$. The cell updates $h$ (and $c$), with the cell input
$v = [s, \tilde I, \tilde\theta]$, so $d_v = d_s + d_I + d_\theta$.

```json
"architecture": {
  "activation": "relu",
  "cell": {"type": "gru"},
  "observable_transform": ["identity", "identity", "exp"]
}
```

The cell is `gru` or `lstm`. Besides the cell's arrays, there are two MLPs, `prior` and
`decoder`. One step is

```
h', [c'] = cell(v, h, [c])                      v = [s, Ĩ, θ̃]
(mean_s, logvar_s) = split(MLP_prior(h'))       prior gives 2 d_s outputs
s' = mean_s + exp(logvar_s / 2) ⊙ ε             ε ~ N(0, I), d_s of them per step
```

and the observation function $g$ is the output map of §5.2 applied to $o$, where

```
(o, logvar_o) = split(MLP_decoder([h, s]))      decoder gives 2 d_y outputs
```

`split` cuts a vector into its first and second halves. `logvar_o`, the decoder's observation
noise, is part of the trained network but not of $g$ in v1. Only $h$, not $c$, feeds the prior
and the decoder. Like the cell, the prior reads the *new* deterministic state $h'$, so from
$k = 1$ on, $s_k$ is a draw given $h_k$. The initial state $x_0$ is whatever the user gives, so
the pair $(h_0, s_0)$ need not be consistent.

$d_h$ comes from `cell/W_hh`, and $d_s$ from half the outputs of the prior. `prior/W0` takes
$d_h$ inputs, and `decoder/W0` takes $d_h + d_s$.

## 6. Validation

A reader rejects a file, naming the entry at fault, when any of the following holds:

- `meta` is missing, is not valid JSON, or has the wrong `format`.
- `version` is one the reader does not know.
- `model` or `cell.type` is unknown, the cell is not one the model type accepts, or a required
  member of `meta`, of a column or of `architecture` is missing.
- A member is unknown anywhere except under `provenance`.
- A column breaks §4: an empty or duplicate name, or `min > max`.
- `observable_transform` does not have one entry per observable, or an entry is unknown.
- An `sd` of §5.2 has an entry that is not positive.
- `dt` is not positive.
- An array the architecture requires is missing, or an array is present that it does not
  define. `reference/…` entries are exempt; they are checked against §7.
- An array is not floating point, contains non-finite values, or has a shape that breaks §5.
- Any other constraint of §5 is broken, such as a `readout` index out of range or repeated.

## 7. Reference rollout (optional)

A producer may include a short rollout computed with its own implementation. It lets a reader
check that it evaluates the same $F$ and $g$, and it is how hwbs tests its readers against a
producer. Entries are laid out `(time, nodes, features)`. Parameters, inputs and observables are
in physical units; states and normals are in the network's own. float64 is recommended, so that
the comparison tests the equations rather than the producer's precision.

| Key | Shape | Content |
| --- | --- | --- |
| `reference/x0` | `(n, d_x)` | Initial states of `n` independent nodes |
| `reference/theta` | `(n, d_θ)` | Parameters, in the order of `parameters` |
| `reference/inputs` | `(K, n, d_I)` | Inputs $I_0, \dots, I_{K-1}$ |
| `reference/epsilon` | `(K, n, d_s)` | The step normals $\varepsilon_0, \dots, \varepsilon_{K-1}$; `rssm` only |
| `reference/x` | `(K+1, n, d_x)` | States, `x[0] = x0`, `x[k+1] = F(x[k], θ, I[k]; ε[k])` |
| `reference/y` | `(K+1, n, d_y)` | Observables, `y[k] = g(x[k], θ)` |

The entries come as a set: either all of them that apply to the model type are present, or none.

## 8. Provenance

`provenance` is free-form. A reader keeps it available but never interprets it. Suggested
members:

| Member | Content |
| --- | --- |
| `producer` | Name and version of the exporting package, e.g. `"ndsr 0.1.0"` |
| `commit` | Version-control revision of the producer |
| `created` | ISO 8601 timestamp of the export |
| `checkpoint` | The checkpoint exported, e.g. `"models/model_001000.pth"` |
| `data` | The training data: `{"path": ..., "sha256": ...}` |
| `config` | The training configuration, as text |

## 9. Versioning

`version` is a single integer. A change that alters how an existing file is read bumps it. That
includes a new required member, a changed meaning, and a changed array layout. A new model type,
a new cell, or a new optional member does not, as long as files that were valid before still
are and still mean the same. A reader rejects versions it does not know.

## 10. How hwbs reads a file

Each model type is a class, named like its `model` string: `DeterministicRNN` and `RSSM`. Both
are a `DiscreteModel` (`design.md` §4.1):

| File | hwbs |
| --- | --- |
| `inputs[].name` | `input_ports` |
| `observables[].name` | `output_ports` |
| `parameters` | `param_spec`. Each is a `ParamSpec` with `default=None` (required), `units` from the column, and `range=(min, max)`, or unbounded if absent. `configure()` warns outside the range |
| `inputs[].min`, `.max` | Informational only. Inputs arrive through couplings, so there is no point at which to check them |
| `dt` | `Model.dt`, intrinsic and read-only |
| state, `deterministic_rnn` | `state_vars` `x0, …, x{d_x-1}` |
| state, `rssm` | `state_vars` `h0, …`, then `c0, …` for LSTM, then `s0, …` |
| — | `additive_ports` is empty: the state is latent |
| `deterministic_rnn` | `stochastic=False` |
| `rssm` | `stochastic=True`. `step` takes the step's $d_s$ normals $\varepsilon$ as an argument, and hwbs draws them in blocks with the rest of the noise (`design.md` §4.5). `from_file(..., sample=False)` sets $\varepsilon = 0$, making the model deterministic |

`DeterministicRNN.from_file(path)` and `RSSM.from_file(path)` each read their own type and
reject the other. `hwbs.models.ann.load(path)` dispatches on `model`. The cell is a part of
the model, not a model class of its own: every cell of §5.3 is a class in
`hwbs.models.ann.cells`, shared by both model types. Scaling happens inside `step` and `observe`, so ports, $\theta$ and the input-noise
amplitude $\sigma^{in}$ are all in physical units, as `modeling.md` requires.

hwbs also rejects a file in which an input name equals one of the generated state variable
names. `set_state_noise` reads a name as an input port where the model has one, and as a state
variable otherwise, so such a name would be ambiguous.

## 11. Not in version 1

- **A stochastic counterpart of `deterministic_rnn`.** Noise in the state update will come as a
  separate model type over the same cells (§5.3), so that `deterministic_rnn` keeps its simpler
  description.
- **Conditioning latents.** A per-node static latent drawn from a prior (ndsr's `n_cond`).
- **Observation noise**, such as the RSSM's `logvar_o`. $g$ is deterministic in hwbs.
- **Sampling count observables.** The format describes intensities; exposure is a property of
  the data, not of the model.
- **Inference networks**, such as encoders and maps to an initial state. In hwbs, warm-up is how a
  latent state reaches a consistent value (`design.md` §4.7).

---

## Appendix A. Producing from ndsr (non-normative)

The exporter belongs in ndsr. This table records the correspondences it needs. Sources are
ndsr's `state_dict` keys and module attributes. "ᵀ" marks a transpose: ndsr's `MLPCell` and
`LinearParamDependentCell` store weights as `(in, out)` and compute `v @ W`.

ndsr trains a `deterministic_rnn` as its `DPDSR` model. Its `f` is the cell, and its `g` is the
observation function. `MLPCell` and `LinearParamDependentCell` number their layers from 1, where
the format's MLPs number them from 0.

| Format | ndsr source |
| --- | --- |
| `dt`, columns | `DataSpec`: `dt`, and the `name` of each entry of `observables`, `inputs`, `parameters`, with `min`/`max` for inputs and parameters |
| `input_scaling/*`, `parameter_scaling/*`, `observable_scaling/*` | The buffers `scale_u.mu/sd`, `scale_theta.mu/sd`, `obs.mu/sd`: the `mu` and `sd` of the `DataSpec` entries, as the model holds and uses them (float32) |
| `observable_transform` | `DataSpec` observable `type`: `continuous` → `"identity"`, `count` → `"exp"` |
| — | Reject `n_cond > 0`, and `n_stoch > 0` for `DPDSR` |
| `deterministic_rnn`, `cell.type` | ndsr's cell `type`: `mlp` (`MLPCell`) → `residual_mlp`, `lpd` (`LinearParamDependentCell`) → `lpv`, `gru` (`nn.GRUCell`) → `gru` |
| `residual_mlp` `cell/W0`, `cell/b0` | `f.cell.cell.W1`ᵀ, `f.cell.cell.b1` |
| `residual_mlp` `cell/W1`, `cell/b1` | `f.cell.cell.W2`ᵀ, `f.cell.cell.b2` |
| `residual_mlp` `cell/alpha`, `cell.with_tanh` | attributes `f.cell.cell.alpha`, `.with_tanh`. These are not in the `state_dict` |
| `lpv` `cell/W_diag`, `cell/W_u`, `cell/W_v` | `f.cell.cell.<same>`ᵀ; `b_diag`, `b_u`, `b_v` as they are |
| `lpv` `cell/offset/W0`, `cell/offset/b0` | `f.cell.cell.W_b1`ᵀ, `f.cell.cell.b_b1` |
| `lpv` `cell/offset/W1`, `cell/offset/b1` | `f.cell.cell.W_b2`ᵀ, `f.cell.cell.b_b2` |
| `deterministic_rnn` `gru` `cell/*` | `f.cell.cell.weight_ih`, `weight_hh`, `bias_ih`, `bias_hh` |
| `deterministic_rnn` `observation` | `IdentityObs` → `identity`; `LinearObs` `g.g.weight/bias` → `observation/W0`, `observation/b0`; `NonlinearObs` `g.g.0.*` → `observation/*0`, `g.g.2.*` → `observation/*1`. `readout` = `list(g.readout_vars)` |
| `rssm` `cell/*` | `f.weight_ih`, `f.weight_hh`, `f.bias_ih`, `f.bias_hh`; `cell.type` = `arch` |
| `rssm` `prior/W0`, `prior/W1` | `h2s.0.weight`, `h2s.2.weight` (and biases) |
| `rssm` `decoder/W0`, `decoder/W1` | `hs2o.0.weight`, `hs2o.2.weight` (and biases) |
| `rssm` `reference/epsilon` | The normals of ndsr's reparameterized draw of `s` |
| `activation` | `"relu"` throughout |

The reference rollout should come from an explicit loop over the generative modules, which
mirrors §5. It should not use `RSSM.sample`, whose time indexing is marked as unsettled in ndsr.
