# hwbs — technical design

The model being simulated is defined in `modeling.md`; this document covers how it is
implemented. Notation follows `modeling.md` throughout.

---

## 1. Scope and principles

1. **JAX-first.** One simulation is one traced, `jit`-compiled function: static shapes, no
   Python control flow over traced values, no mutation inside the loop, explicit PRNG keys.
   Most of what follows is a consequence.
2. **Three layers** (§2): a mutable, validating specification API; a frozen compiled plan;
   a pure runtime. The user writes the first, the runtime executes the third.
3. **A model is a description.** It knows `$f$`/`$F$`, `$g$`, its port names and its parameter
   names. It does not know `$\Delta$` (unless intrinsic), the integration method, the node
   count, connectivity, noise or monitors — those belong to the subnetwork.
4. **One connection concept.** Intra-subnetwork coupling is the case `source is target`.
5. **Named structure, indexed sequences.** Ports, parameters and subnetworks are addressed by
   name; monitors are an ordered list addressed by index.
6. **Array layout is `(time, nodes, features)`.** An array carrying a subset of those axes
   keeps their relative order and drops the rest: a state slice is `(n_nodes, d_x)`, an
   observable slice `(n_nodes, d_y)`, an input buffer `(n_nodes, d_I)`, a history buffer
   `(horizon, n_nodes, d_y)`, a monitor output `(n_samples, n_nodes, n_channels)`. Model
   functions are written for one node and so see the feature axis alone. Connectivity matrices
   sit outside the rule: `$W^c$` and `$D^c$` are `(n_tgt, n_src)` — two node axes, indexed
   `[to, from]`, no feature axis. A sparse connection (§4.8) replaces the source axis with a
   fan-in axis and carries the source index explicitly; the `[to, from]` reading of an entry is
   what survives.

Out of scope for v1: adaptive time stepping, spiking or event-driven models, external stimuli,
plotting, multi-device sharding.

### Vocabulary

| `modeling.md` | code |
| --- | --- |
| `$f$` / `$F$` | `Model.dfun` / `Model.step` |
| `$g$` | `Model.observe` |
| `$x_i$` | subnetwork state, `(n_nodes, d_x)` |
| `$y_j$` | observables, `(n_nodes, d_y)` |
| `$\theta_i$` | `Subnetwork(parameters={...})` |
| `$\psi$`, `$\phi$` | trained weights, held by the `Model` |
| `$\varepsilon$` (`trained_model_format.md`) | the `eps` of `Model.step`, `Model.n_eps` per node and step |
| `$I_{i,m}$` | input buffer, `(n_nodes, d_I)` |
| `$W^c$`, `$D^c$` | `Connection.weights`, `.delays` (or `lengths` + `velocity`) |
| `$\pi^c_{src}$` | `source=` + `reduce_ports=` |
| `$\pi^c_{tgt}$` | `ref_port=` |
| `$h^c_{pre}$` | `Coupling.pre` |
| `$h^m_{post}$` | `Subnetwork.set_post(port, ...)` |
| `$\Sigma_i$` | `Subnetwork.set_state_noise(port, sigma=)` |
| `$\sigma^{in}_{i,m}$` | `Subnetwork.set_input_noise(port, sigma=)` |
| `$\Delta$` | `Subnetwork(dt=)`, or `Model.dt` if intrinsic |
| `$T_w$` | `window=` on a `mean` bridge |
| `$\Delta_{mon}$`, `$T_{mon}$`, `$T^{+}_{mon}$` | `Monitor(dt=)`, `Monitor(window=)`, `Monitor(align=)` |
| resampling choice | `bridge=` |

---

## 2. Architecture

```
  SPEC          Model, Subnetwork, Connection, Monitor        mutable, validating
   │            (this is exactly docs/usage_sketch.py)
   │  configure(T, warmup): resolve names, build schedule, size buffers,
   │                        fix scan lengths, allocate outputs
   ▼
  PLAN          Plan   — static: shapes, buffer lengths, run length, schedule, callables
   │            Params — dynamic: weights, delays, per-node parameters, noise amplitudes
   │  jit
   ▼
  RUNTIME       run(plan, params, state) -> (state, outputs)     pure
                  prologue:  params -> gather offsets, bridge weights
                  lax.scan:  superstep body
```

- Three places do work, and the rest of this document names them: the **host** — plain
  Python/NumPy *outside* the jitted function, where exact `Fraction` arithmetic is available,
  covering `configure()` and the checks run before each call; the **prologue** — inside the
  jitted function but ahead of the loop, run once per call on traced arrays; and the **scan
  body** — the loop itself, run once per superstep.
- `Plan` is a **static** argument to the jitted function: hashable, no arrays — shapes, buffer
  lengths, the run length, the schedule, and the model / stepper / coupling callables. `Params`
  and `SimState` are **pytrees**, so `jax.grad` with respect to weights, per-node parameters or
  delays and `jax.vmap` over parameter sweeps work without recompiling.
- What sorts a quantity into `Plan` is **what `jit` must specialize on**, not what conceptually
  belongs to the network. That is why the run length sits in `Plan` even though it is a property
  of a run rather than of a model — a `lax.scan` length is always a Python integer, so `T` was
  never dynamic to begin with — and why the delays do not, even though they look structural.
- **Delays are dynamic** (§4.4), the `ceil`/`nearest` connections of §4.4 excepted.
  `configure()` does not resolve `$D^c$` into index tables; everything derived from a delay is
  computed in the **prologue**, once per call, and is therefore a function of `Params` rather
  than a compile-time constant. What `configure()` fixes is the *bound* — the history-buffer
  horizon — not the delays.
- **A sparsity pattern is dynamic; its width is not** (§4.8). The same rule reaching the second
  quantity that looks structural and is not. Only the *shape* of a gather must be static — its
  indices may be traced — so a connection's fan-in width sits in `Plan` while the source indices
  are an integer leaf of `Params`. Swapping one connectome for another that fits the same width
  recompiles nothing, and `Plan` never has to hold an array it could not hash.
- The plan is **internal**. `simulate(parameters=...)` re-runs a configured network with
  different `Params` and is the supported route to sweeps and gradients. It takes overrides,
  not a `Params`: a dict in user units and under the spec's own names, everything unnamed
  keeping its configured value. A subnetwork is keyed by name, with any of `'parameters'`
  (`$\theta$` by name), `'state_noise'` and `'input_noise'` (amplitudes by the name given to
  `set_state_noise` / `set_input_noise`); a connection is keyed by the handle `Network.connect()` and
  `Subnetwork.connect()` return, with any of `'weights'`, `'delays'` (ms), `'lengths'` and
  `'velocity'` — for a sparse connection, its per-edge quantities edge by edge (§4.8).
  `network/parameters.py` converts them with `jnp` on the leaves, so a leaf may be
  traced — `vmap`, `grad` and `jit` reach the parameters through `simulate` itself — and checks
  what needs a concrete value (bounds, finiteness, `ParamSpec` ranges) only when it has one.
  What is static stays with the spec: whether a subnetwork draws, how a connection's delays are
  spelled, and the `ceil`/`nearest` delays, which `parameters=` rejects. `Result` and `Series`
  are pytrees, with the time labels static, so a whole `Result` comes out of a `vmap`. Building
  the configured `Params` is forced to evaluate eagerly, so that a first `simulate()` inside a
  `jit` does not cache that trace's tracers on the network.
- `configure(T=None, warmup=None)` is called automatically by `simulate()`, which passes its
  own `T` and `warmup`, so the user is never obliged to call it. It has two stages: without
  `T` it validates, resolves names, sizes the history buffers and builds the schedule — the
  whole structural part, so `net.configure()` on its own is still a useful early error check;
  with `T` and `warmup` it also fixes the two scan lengths and allocates the monitor outputs.
  The completed plan is cached on `(T, warmup)`, so a loop over parameter values at one run
  length compiles once, and re-running at a new `T` recompiles rather than failing.
- Connections declared via `Subnetwork.connect` are accumulated on the
  subnetwork and harvested when the `Network` is built — a subnetwork is fully specifiable
  before any network exists. A subnetwork belongs to exactly one network.
- Validation is eager wherever a single object suffices (port names at `connect` and
  `set_monitors`, shapes at assignment, every parameter supplied or defaulted when the
  `Subnetwork` is built, a monitor's `dt`, `window` and `align` against the subnetwork
  `$\Delta$` at `set_monitors`, a connection's delays against its own `max_delay` when it is
  declared, state noise against the model's ports and the subnetwork's stepper at
  `set_state_noise`, input noise against the model's ports and formalism at `set_input_noise`);
  the rest happens at `configure()`. Errors quote user-facing names.

**Checked at `configure()`:** subnetwork names unique — `Result` indexing and the PRNG key
derivation (§4.5) both rest on it; every `$\Delta$` an integer multiple of the smallest, and the
resulting superstep within the unroll limit (§5);
`bridge` given whenever source and target rates differ; `ceil`/`nearest` used only with static
delays, and never resolving past the reader's current tick (§4.4); every delay within the
declared `max_delay` of its connection (again, for delays supplied after declaration);
`T` and `warmup` integer multiples of the superstep, and `T` an integer
multiple of every monitor `dt`; weight and delay matrix shapes `$(n_{tgt}, n_{src})$`, and for
a sparse `$W^c$` its widest row within the declared `max_fan_in` and its support contained in
that of a sparse `lengths` / `delays` (§4.8);
`ref_port` present iff the coupling has `needs_target`; identity `$h^m_{post}$` on ports with
no couplings; initial state and any explicit history matching the model and the computed
horizon.

---

## 3. Package layout

```
src/hwbs/
  __init__.py        public API
  typing.py          Array, ArrayLike, Key, PortName, Time, Theta aliases
  errors.py          ConfigurationError, PortError, RateError; ParameterRangeWarning
  timegrid.py        ms convention; dt as Fraction; base tick = min dt; multiples, lcm

  models/
    base.py          ContinuousModel / DiscreteModel protocols; ParamSpec
    params.py        named per-node parameters -> arrays; broadcasting
    library/         wilson_cowan.py, montbrio.py, linear.py (analytic test reference)
    ann/             trained models (trained_model_format.md): layers.py dense layers and MLP;
                     cells.py the cells; trained.py Column, Scaling and the shared base;
                     deterministic_rnn.py, rssm.py; format.py reads and validates a file; load()

  integrate/
    base.py          Stepper protocol
    deterministic.py euler, heun, rk4
    stochastic.py    euler_maruyama, heun_stochastic
    discrete.py      pass-through stepper for DiscreteModel

  connectivity/
    connection.py    Connection spec
    coupling.py      Coupling protocol; Direct, Difference, Kuramoto, Sigmoidal
    select.py        pi^c as a coefficient vector over output ports
    delays.py        ms -> base ticks; horizon bound; the static path for ceil/nearest
    sparse.py        edge-list connectivity: canonicalization, the fan-in layout, padding
    history.py       observable ring buffers, the buffers derived from them, delayed gather
    bridge.py        floor / ceil / nearest / linear / mean: where each read lands

  ports.py           input-port configuration: h_post, input noise, accumulation
  noise.py           noise-amplitude containers; PRNG key derivation and threading

  monitors/
    base.py          Monitor protocol; MonitorState; the stateful-transform protocol
    select.py        reduce_ports: none / sum / mean / coefficient vector
    temporal.py      TemporalAverage; Raw and Subsample as default-setting constructors
    bold.py          Balloon–Windkessel

  network/
    subnetwork.py    Subnetwork spec
    network.py       Network; connect(); configure(); simulate()
    schedule.py      multi-rate schedule; superstep construction
    compile.py       spec -> Plan + Params
    parameters.py    simulate(parameters=...): overrides in user units -> Params
    plan.py          frozen Plan dataclasses; the Params pytree

  runtime/
    state.py         SimState pytree; initial conditions, history, warm-up
    prologue.py      Params -> gather offsets and bridge weights, once per call
    kernel.py        one subnetwork step
    loop.py          superstep body; lax.scan driver

  result.py          Result, Series
```

| Concern | Owner |
| --- | --- |
| `$f$`, `$F$`, `$g$`, port and parameter names | `models/` |
| turning `$f$` into a step of size `$\Delta$` | `integrate/` |
| who talks to whom, how far, how strongly, through what | `connectivity/` |
| what a port does with what arrives (`$h^m_{post}$`, `$\sigma^{in}_{i,m}$`) | `ports.py` |
| node count, per-node `$\theta$`, stepper, local clock | `network/subnetwork.py` |
| rate reconciliation, schedule, validation | `network/schedule.py`, `compile.py` |
| executing the loop | `runtime/` |
| what is recorded, at what rate | `monitors/` |

---

## 4. Core abstractions

### 4.1 Model

```python
class ContinuousModel(Protocol):
    state_vars:   tuple[str, ...]        # n_state = len(state_vars); likewise for the ports
    input_ports:  tuple[str, ...]
    output_ports: tuple[str, ...]
    param_spec:   Mapping[str, ParamSpec]
    additive_ports: Mapping[str, str]    # port -> the state var it feeds additively

    def dfun(self, x: Array, theta: Theta, u: Array) -> Array: ...
    def observe(self, x: Array, theta: Theta) -> Array: ...

class DiscreteModel(Protocol):
    ...                                  # same attributes
    dt: Time                             # intrinsic, read-only, ms
    stochastic: bool = False             # whether F draws
    n_eps: int = 0                       # the standard normals F takes per step, if it draws

    def step(self, x: Array, theta: Theta, u: Array, eps: Array | None) -> Array: ...
    def observe(self, x: Array, theta: Theta) -> Array: ...
```

`Theta` is one node's `$\theta_i$` — the model-facing parameter bundle. It is *not* `Params`,
the dynamic pytree of §2, which holds `$\theta$` for every node alongside weights, delays and
noise amplitudes. A `ParamSpec` is what the model declares about one entry of `$\theta$`: its
default, its units, and the range outside which `configure()` warns.

All model functions are written **for a single node**; `vmap` over nodes is applied in
`compile.py`, so model code stays readable and the batching strategy stays replaceable.
`observe` is separate from the dynamics because for a trained model the output ports are a
decoding of a latent state, not the state itself. Trained weights (`$\psi$`, `$\phi$`) live on
the model and are shared by all its nodes; `$\theta_i$` lives on the subnetwork and has a
leading node axis. `additive_ports` is what makes `set_state_noise(port)` checkable — and,
being a mapping rather than a set, it also says *which* diagonal entry of `$\Sigma_i$` the port
names.

`DiscreteModel.step` takes `eps` because `$F$` may be probabilistic. A model says whether it is
with `stochastic`, and how many standard normals one step of one node takes with `n_eps`; `$F$`
is then a deterministic function of its arguments and `eps`, which carries all of its randomness
(`trained_model_format.md` §1). One that draws gets its node's `(n_eps,)` normals per step, drawn
by the loop in blocks with the rest of the noise (§4.5); one that does not gets `None`, so that a
network of deterministic models carries no PRNG machinery at all. `validate_model` rejects a
stochastic model with `n_eps = 0`. Normals rather than a key: a key would have the model draw
for itself, once per node and step, and so pay the per-step cost that drawing in blocks removes
for the other noise. A model that needs other than Gaussian draws would bring a key back. A
discrete subnetwork's stepper is a pass-through (`integrate/discrete.py`): it calls `$F$` and adds
the state noise `$\sqrt{\Delta}\,\Sigma\,\eta$`, scaling it itself as the continuous schemes do,
so the `$\sqrt{\Delta}$` sits in one place for both formalisms.

**Trained models.** `models/ann/` reads the files of `trained_model_format.md`, which is
normative for them; this paragraph covers how the code is laid out. Each model type is a class,
`DeterministicRNN` and `RSSM`, built on `TrainedModel` (`trained.py`). A model is built from its
**parts**, all public in `hwbs.models.ann`: `Column`s for its interface, `Scaling`s, `MLP`s
(`layers.py`) and a cell from `cells` (`ResidualMLP`, `LPV`, `GRU`, `LSTM`, one callable of
`(v, x, [c])` each, shared by both model types). The constructors take the parts by keyword, with
the scalings and transforms defaulting to the identity, so a model can be built in memory as
readably as it is described. Checks sit with what they concern: a part checks its own arrays
(a cell, that its arrays agree on `d_x` and `d_v`), and a constructor checks that its parts fit
the interface and each other. The base reads the columns into ports and `param_spec` (required
parameters, the training range as `range`), holds the intrinsic `dt` exactly, and applies the
scaling inside `step` and `observe`, so that everything the user touches is in physical units.
Weights are float64 NumPy constants, cast to the state's dtype where they are used.

`from_file` is a second way to the same constructor. `format.py` is host-side NumPy: it opens
the container, checks the metadata and the arrays' dtypes and values, and hands the arrays over
in an `Arrays` reader that records what is read. The model type builds its parts from it, each
named by its prefix in the file so that its errors name arrays by their keys, and calls its
constructor; an array left unread is then rejected as one the architecture does not define.
Every check but those of the file itself is thus the same for a model read and a model built. A
file's provenance and reference rollout are kept as `Model.provenance` and `Model.reference`,
empty for a built model. `from_file` reads one model type and rejects the other;
`hwbs.models.ann.load` dispatches on `model`. `RSSM(..., sample=False)` declares itself
deterministic, so it is given no `eps` and its `$s'$` is the prior mean.

### 4.2 Subnetwork and input ports

```python
Subnetwork(model, name=..., size=n, parameters={...}, method=..., dt=...)
```

Owns the node count, `$\theta$` as a dict of name → scalar or `(n,)` array, the stepper, its
clock, its port configuration, its monitors, and the connections declared through it.
A continuous model requires `method` and `dt`; a discrete model takes `dt` from the model and
rejects both a conflicting `dt` and any `method` (its `method` is `None`).

An **input port** is a configured object, not just an index: it carries `$h^m_{post}$` and,
for discrete-time models, `$\sigma^{in}_{i,m}$`. Contributions from all couplings targeting the
port are summed, then `$h^m_{post}$` is applied once, then input noise is added — the order in
`modeling.md`, not per-coupling post-processing. Both are configured per subnetwork, so two
subnetworks sharing a model may differ.

A port with no couplings must keep the identity `$h^m_{post}$`; `configure()` raises
otherwise. This is what lets the runtime apply post unconditionally: with identity,
`$h^m_{post}(0) = 0$`, so an unconnected port contributes nothing and no special case is
needed. Any other post would silently inject the constant `$h^m_{post}(0)$`. Input noise on
such a port is fine and is not a special case: it drives the model with noise alone.

`set_post(port, post)` takes `'identity'`, `'tanh'`, `'sigmoid'` or `'relu'`, or a function. The
function receives the port's summed input for all nodes, `(n_nodes,)`, and must act
elementwise — `configure()` checks the shape it returns. It is part of the static plan, so it is
hashed by identity, as functions are.

### 4.3 Connections and coupling

```python
Connection(
    source=(subnet, 'L23E'), target=(subnet2, 'e'),
    weights=W,                       # (n_tgt, n_src), [to, from]
    lengths=L, velocity=v,           # or delays=D directly, ms
    reduce_ports=None,               # with source=[...] gives pi_src; required iff
                                     #   source= names more than one port
    coupling=coupling.Direct(),
    ref_port=None,                   # pi_tgt; only for couplings with needs_target
    bridge=...,                      # required when the two rates differ
    window=...,                      # T_w, for bridge='mean'; defaults to dt_tgt
    max_delay=None,                  # ms; horizon bound (§4.4). Defaults to max(D) at
                                     #   configure time; declare it to sweep beyond that.
                                     #   min_velocity= is the equivalent with lengths=
    max_fan_in=None,                 # bound on the edges arriving at any one target node,
                                     #   for a sparse weights= (§4.8). Defaults to the
                                     #   widest row at configure time; declare it to swap
                                     #   in patterns with wider rows
)
```

A `Connection` is built by `Network.connect()` or `Subnetwork.connect()`, which
are the user-facing spellings; the signature above is its full parameter set.

`$\pi^c_{src}$` and `$\pi^c_{tgt}$` are stored as **coefficient vectors over output ports** —
one-hot for a single port, uniform for a mean, arbitrary for a weighted mean. Their linearity
is what allows the runtime to reduce before or after resampling, whichever is cheaper.

The vector is also the user-facing form: `reduce_ports` is `'sum'`, `'mean'`, or a sequence of
coefficients over the ports named in `source=`. A weighted mean is spelled as that sequence
rather than as a separate `weights=`, which would collide with the connectivity matrix. Because
`$\pi^c$` is scalar-valued, a connection has no "keep the ports apart" option: `reduce_ports` is
required exactly when `source=` names more than one port. A monitor takes the same values plus
`'none'`, which is meaningful there (§4.6).

```python
class Coupling(Protocol):
    needs_target: bool
    def pre(self, src: Array, tgt: Array | None) -> Array: ...   # post-pi, one value per node
```

`pre` acts elementwise, with broadcasting: `src` is the delayed, `$\pi^c_{src}$`-reduced value of
every (target, source) pair, `(n_tgt, K)` (§4.8), `tgt` is `$\pi^c_{tgt}$` of the target's
current observables, `(n_tgt, 1)`, or `None`, and the result is `(n_tgt, K)`, which the weights
multiply before the sum over `K`. A coupling sits in the static plan, so it must be hashable — a
frozen dataclass is the natural spelling.

The binary signature is adopted now because it is public API and expensive to change later.
v1 ships `Direct` (`(src, tgt) -> src`, `needs_target = False`), `Difference` (`src - tgt`) and
`Kuramoto` (`sin(src - tgt)`), both `needs_target`, and `Sigmoidal(gain, midpoint)`
(`1 / (1 + exp(-gain (src - midpoint)))`); conductance-style couplings fit the same signature.
`$h^m_{post}$` is deliberately *not* on this protocol — it belongs to the port (§4.2).

For a coupling with `needs_target`, `$y_i(t)$` is free: at the start of a step the incoming
state is `$x_i(t)$`, so `observe` gives it directly. `ref_port` names a single output port of
the target model in v1; it can accept a list plus a reduction later without breaking callers.

### 4.4 History, delays and bridges

**Time is an integer.** Everything the loop does with time is integer arithmetic on **base
ticks**. `dt_base` is the smallest `$\Delta$` in the network (§5); subnetwork `S` steps every
`m_S = $\Delta_S$ / dt_base` ticks; `SimState` carries one integer tick counter `n`. Which
subnetwork fires on which tick, where a monitor emits, how far back a gather reaches — integers
throughout, so no float comparison ever decides which grid point something lands on.

The delay is the single exception. `Params.delays` holds `$\tau^c_{ij}$` **in base ticks**,
converted from milliseconds on the host, where `$\Delta$` is an exact `Fraction`. It stays a
float, because a delay need not land on a grid point — that is exactly what `linear`
interpolates across and what makes a gradient with respect to conduction velocity meaningful.
Past that conversion, milliseconds do not reappear until the results are labelled.

The conversion reads a delay the way §5 reads a time step: as the decimal it looks like. Dividing
by the exact `Fraction` is not enough on its own, because the float is already off the decimal —
`0.07` ms against a `0.01` ms tick is `7.000000000000001` ticks, and every bridge that rounds `q`
up would read one sample too far back. So a tick count within a few ulp of an integer
(`SNAP_ULPS` in `connectivity/delays.py`) is taken to be that integer. The rule is applied on the
host for `delays=` and in the prologue for `lengths` / `velocity`, at the working precision there;
in the prologue the correction is held constant under differentiation, so snapping never zeroes a
delay's derivative.

**The history buffer.** Each subnetwork keeps one ring buffer of **observables**,
`(horizon, n_nodes, d_y)`; states are never buffered, and nothing but the observables is
stored — not even a write pointer, which the tick counter gives. `S` writes one
entry every `m_S` ticks: the observable at the endpoint of the step it has just taken.

The buffer is addressed **by absolute tick, never by recency** — the entry for tick `n` sits in
slot `(n / m_S) mod horizon`. No stamp is stored alongside it; the tick is recoverable from the
counter, and the point of writing the arithmetic this way is that a multi-rate read never
becomes "count backwards from now", which is where off-by-ones live. It also makes one
otherwise-alarming fact ordinary: a slow subnetwork's newest entry is for a tick up to
`m_S - 1` ahead of the current one, because it wrote the endpoint of a step it has already
taken. That is the look-ahead entry `linear` interpolates against.

A subnetwork no connection reads keeps no buffer at all.

`horizon = ceil(max_delay / $\Delta$) + n_w + 2`, counted in *this subnetwork's own samples*
rather than in ticks: `n_w` for the averaging window, one entry for the look-ahead, and one of
margin so a write never lands on the oldest entry still needed. `max_delay` and `n_w` are
maxima over the connections *sourcing* it, and `max_delay` is in turn a maximum over each
connection's **support**: the delay of a pair carrying no weight sizes nothing. That matters
most for the ordinary tractography pairing of a dense `lengths` matrix with a sparse `$W^c$`
(§4.8), where the longest tract in the matrix need not be a tract anything travels along.

**The gather.** Target `T` fires at tick `n` and wants `S` at `n - $\tau_{ij}$`. Measured in
`S`'s own samples that is

```
q_ij = (n - tau_ij) / m_S      floor(q) picks the sample, q - floor(q) is the fraction
```

`floor`, `ceil`, `nearest` and `mean` round `q`; `linear` weighs the pair. `nearest` breaks a
tie towards the earlier sample, the one that is never ahead of the reader. Dividing by the
integer `m_S` rather than by a float step is what keeps a delay that is a whole number of source
steps — `$\tau = 5.0$` against `$\Delta_{src} = 0.1$` — landing on sample 50 exactly rather than
on 49.9999.

The **offset** from `S`'s newest sample back to `floor(q)` depends on `n` only through
`n mod m_S`, and `m_S` divides the superstep, so it depends only on the tick's phase within the
superstep — which is static. Every delay-derived quantity is therefore computed **once per call
in the prologue**: one integer offset matrix per (connection, firing phase), plus a fractional
weight matrix for `linear`. The scan body does nothing but integer gathers, at the cost of a
constant index matrix.

**Delays are dynamic.** `$D^c$` consequently lives in `Params`, not `Plan`, and `configure()`
never resolves it into an index table. What that buys is that a conduction-velocity sweep is one
compilation and one `vmap` rather than one compilation per velocity; with `lengths` +
`velocity`, `$v$` is a single traced scalar and `$D^c = L^c / v$` is formed in the prologue. Two
constraints follow, both enforced at `configure()`:

- **The horizon is a shape, so it must be declared rather than discovered.** The buffer is
  sized from `max_delay`, which defaults to the largest delay present at configure time.
  Sweeping to *longer* delays — a lower velocity — requires declaring `max_delay=` (or
  `min_velocity=`) on the connection. Overrunning the horizon at runtime is silent: the
  arithmetic wraps modulo `horizon` and returns a stale entry, and `jit` cannot raise. A
  host-side bound check runs on every non-traced `simulate()`; under `vmap` or `grad` the
  declared bound is the only protection, which is why it is declared and not inferred.
- **`ceil` and `nearest` keep static delays.** Their causality check below is decidable only
  when `$\tau^c_{ij}$` is known at configure time, so connections using those two bridges hold
  `$D^c$` in `Plan` and changing it recompiles. `floor` is safe by construction, `mean`
  resolves through a floor index, and `linear` is safe by the argument below — the three
  bridges that carry the multi-rate work stay dynamic.

**Gradients with respect to delays exist only through `linear`.** `floor`, `ceil`, `nearest`
and `mean` resolve a delay into an integer index, so the result is piecewise constant in
`$\tau$` and the derivative is zero almost everywhere — uninformative, not merely awkward.
`linear`'s fractional weight is continuous in `$\tau$`, and its gradient is the exact
derivative of the piecewise-linear interpolant. Fitting a conduction velocity by gradient
descent is therefore a `linear`-bridge operation.

**Every bridge is available in any direction** — the rate relation makes some choices natural,
not obligatory — and all of them read from the source's own grid; nothing is ever materialized
on the target's grid. What differs between them is the gather:

| bridge | reads | extra state |
| --- | --- | --- |
| `floor`, `ceil`, `nearest` | one sample, via the prologue's `(n_tgt, n_src)` index matrix | none |
| `linear` | two samples plus the prologue's `(n_tgt, n_src)` weight matrix | none |
| `mean` | one sample of a windowed-mean signal derived from the buffer | one derived ring buffer per (source subnetwork, `$\pi^c_{src}$`, distinct `$T_w$`) |

`mean` is the only one needing state, and it earns it: evaluating the window per connection
would need an `(n_tgt, n_src, n_w)` gather, which is the one real memory blow-up here. The
windowed mean depends only on the source and `$T_w$`, so it is computed once per source step
and then gathered with integer offsets exactly like `floor`. With the default
`$T_w = \Delta_{tgt}$` that is one buffer per (source, distinct target rate) actually used, and
none at all if no connection uses `mean`.

The derived buffer is keyed by `n_w` rather than by `$T_w$`, since that is all the mean depends
on. It is also reduced by `$\pi^c_{src}$` (§4.8), so every connection in fact reads a derived
buffer `(horizon, n_nodes)`, keyed by (`$\pi^c_{src}$`, `n_w`) and shared by the connections
agreeing on both; `n_w = 1` is the reduced history, which is what `floor` and the other bridges
read. Each buffer is a ring like the history, addressed by the same absolute sample index, with
a horizon of its own, `ceil(max_delay / $\Delta$) + 2` over the connections reading it. At
`t = 0` it is derived from the past the history holds, exactly as the loop derives it later —
which is what the history's `n_w` extra entries are for, and why an explicit `history=`
determines the derived buffers as well.

**Only `linear` may read ahead.** The value a bridge delivers must belong to a tick at or
before `n`, the reading step's own tick: no step is driven by a source value from its own
future, even when the buffer holds one. `linear` satisfies this by construction — it evaluates
at `n - $\tau_{ij}$`, and that one of its two bracketing samples belongs to a later tick is
invisible in the result. That bracket is what the look-ahead entry exists for. `floor`
satisfies it trivially. `ceil` and `nearest` do not: they round `q` up, to a sample that can
belong to a tick after `n`. They are safe when every target tick falls on the source grid —
that is, when the source is not the slower of the two — or when the delay is at least one
source step, since then a source sample always lies between `n - $\tau_{ij}$` and `n`. Tick
phases are static, and so, for these two bridges, are the delays, so `configure()` can decide
this and reject the unsafe combination rather than silently degrading to `floor`. What it
checks is the exact condition rather than that sufficient one — the rounded sample's tick is at
or before `n` at every phase the target reads at — so `nearest` also takes a delay of half a
source step, for which it always rounds back.

`linear` at a grid point reads its lower sample with weight one and its upper with weight zero.
The upper is then a sample that need not exist yet, so its offset is clamped to the newest; the
weight is exactly zero, the result is the lower sample bitwise, and `linear` agrees with `floor`
wherever the read lands on the source grid.

A dense delayed gather is `take_along_axis` over the prologue's index matrix followed by a
reduction over the source axis, `$O(n_{tgt} n_{src})$` per connection per step, which is fine at
whole-brain `N`. It is a gather and not a matrix product, and unavoidably so: every entry reads
the buffer at a different tick, so `$W^c$` cannot be contracted against any single history
slice. That is the fact §4.8 works within — sparsity shrinks the gather, it does not turn it
into an SpMV.

### 4.5 Noise and randomness

State noise `$\Sigma_i$` is consumed **inside the stepper**, because the `$\sqrt{\Delta}$`
scaling is part of the integration scheme; it is stored as a per-node vector over state
variables (diagonal `$\Sigma$`). `set_state_noise(name, sigma=)` resolves `name` as an input
port if the model has one by that name — in which case it must be in `additive_ports`, and the
entry set is the state variable that port feeds — and as a state variable otherwise. The two
readings agree wherever both exist, and a model where they would not is rejected at
`configure()`. This is what lets a latent-state model, which exposes no additive port, address
its noise at all.
Input noise `$\sigma^{in}_{i,m}$` is added to the port buffer after `$h^m_{post}$`, and only
for discrete-time models; like `$\Sigma_i$` it broadcasts from a scalar or is given per node, and
like `$\Sigma$` below it sits in `Params`, one `(n_nodes, d_I)` array per subnetwork, zero in the
columns of ports without noise.
Noise on a continuous-time subnetwork forces a stochastic stepper (a discrete one has no stepper
to choose); pairing it with `rk4` is rejected rather
than silently promoted. Both checks need only the subnetwork, so `set_state_noise` makes them
when it is called; the error names the stochastic counterpart of the method given, where there
is one (`euler_maruyama` for `euler`, `heun_stochastic` for `heun`).

`$\Sigma$` sits in `Params` as one `(n_nodes, d_x)` array per subnetwork, zero in the columns
no noise was set on, so an amplitude can be swept or differentiated without recompiling;
whether a subnetwork has noise at all is static, in `Plan`. The `Stepper` takes `sigma` and the
step's standard normals `$\eta$` alongside `dt`, both `None` without noise, and makes the
increment `$\sqrt{\Delta}\,\Sigma\,\eta$` itself: the scaling, and which stages share the
increment, belong to the scheme, while drawing `$\eta$` belongs to the loop (*Keys*, below). The stochastic methods are for noise that is
additive and diagonal, which is all v1 has, so the Itô and Stratonovich readings coincide:
`euler_maruyama` is `$x + \Delta f(x) + \mathrm{d}W$`, and `heun_stochastic` predicts
`$\tilde x = x + \Delta f(x) + \mathrm{d}W$` and corrects to
`$x + \tfrac{\Delta}{2}(f(x) + f(\tilde x)) + \mathrm{d}W$` with the same `$\mathrm{d}W$`.
Without noise each is its deterministic counterpart, operation for operation.

**Keys.** A subnetwork needing randomness carries one key in `SimState`, which stays as it is
over a run. Ahead of the loop it is split into one key per consumer present — state noise, input
noise and a probabilistic `$F$`, always in that order — so a subnetwork with state noise alone
splits in one. The noise of the subnetwork's step `j`, the step from its sample `j` to `j + 1`,
is drawn with `step_key(k, j)`: `j` folded into the consumer's key, low 32-bit word then high, so
that no step count wraps into a repeat. `j` is counted on the subnetwork's own grid since the
initial condition, warm-up included — not in base ticks, which a faster subnetwork elsewhere in
the network would renumber. Each consumer draws for every node at once: `k_state` an
`(n_nodes, d_x)` array of `$\eta$`, `k_input` an `(n_nodes, d_I)` one of `$\eta^{in}$`, and
`k_model` an `(n_nodes, n_eps)` one of `$\varepsilon$`, whose rows the `vmap`ped `$F$` takes. A
subnetwork with no noise and a deterministic model carries no key, so a deterministic network
runs with no PRNG machinery at all. Initial keys are
`split(root, n_subnets)` assigned in **name-sorted order**, so permuting the subnetwork list
changes nothing (§5) — sorted rather than hashed because Python's `hash()` on strings is salted
per process. Every subnetwork takes its place in that split whether or not it draws, so adding
noise to one leaves the streams of the others as they were.

A step's noise is thus a function of its key and its index alone. Chained runs, warm-up and
`state=` continue the stream with no bookkeeping beyond the tick counter `SimState` already
carries; a shorter run is a prefix of a longer one; and the noise can be drawn ahead in any
grouping without changing it. The loop uses that: it runs **blocks** of `noise_block`
supersteps, an outer `lax.scan` over whole blocks and one shorter block for the remainder, and
each block starts with a single draw of the state noise, the input noise and the model's
normals of all its steps, `vmap`ped over their indices. One draw per step is a few small
operations whose fixed cost dominated the step of a small network on CPU — about half of it for
76 nodes. `noise_block` is chosen at
`configure()` from the normals a superstep draws (`noise.block_size`): about 1024 normals a
block, but no fewer than 8 supersteps and no more than 64, and never more than 2^22 normals.
It is in `NetworkPlan` and changes speed only. A probabilistic `$F$` is drawn ahead like the rest,
because it takes standard normals rather than a key (§4.1).

**The root key is `simulate(init=..., key=...)`** — a settled part of the public API, agreed
with the project owner as the completion of `usage_sketch.py`, which calls `simulate()` with
noise configured and no seed. `key` is a JAX PRNG key or an integer seed; it defaults to a
fixed seed, so a run is reproducible unless asked otherwise, and a sweep over realizations
passes distinct keys. It goes with `init=` only: a `state=` carries its own keys, and `key=`
alongside it is an error, exactly as `history=` is.

A stochastic multi-stage stepper uses **one increment per step, not one per stage** — Heun-
and Milstein-type schemes need predictor and corrector to share the increment `$\Delta W$`, and
a per-stage draw silently costs the scheme its strong order. The stepper is accordingly given one
standard normal per state entry and step.

### 4.6 Monitors

A monitor is a pipeline: reduce over ports → optional stateful transform → temporal average →
emit. `reduce_ports` acts across ports, never across nodes: `'none'` keeps each port as its own
channel, while `'sum'`, `'mean'` and a coefficient sequence — the values a connection takes
(§4.3) — collapse them to one. `Bold` uses the stateful stage for the Balloon–Windkessel model,
so `monitors/base.py` must give monitors state.

`Bold` integrates that state at the monitored subnetwork's `$\Delta$`; there is no second
internal rate to reconcile against the time grid. Where `$\Delta$` is too coarse for the
hemodynamic equations, it substeps a fixed number of times per sample with the reduced signal
held constant, the count being decided from `$\Delta$` at configure time and thus static.

The state rides in `SimState` as one `MonitorState` per monitor, its ring alongside the state of
its transform. The transform sits in the static plan as a hashable object carrying its own
arithmetic — rest state, advance, signal — so the averaging code never names `Bold`. `Bold` is a
`TemporalAverage` with that stage added: same `dt`, `window` (defaulting to `dt`, as for every
monitor), `align` and `reduce_ports`, each channel driving haemodynamics of its own. The
equations are Friston et al. (2000) in the log-space states of Stephan et al. (2007), which keep
flow, volume and deoxyhaemoglobin positive; the constants are keyword arguments in ms units
(`kappa = 0.65e-3` ms⁻¹, `gamma = 0.41e-6` ms⁻², `tau = 980` ms, an efficacy of `1e-6` ms⁻² per
unit of the reduced observable) with the classic output coefficients `k1 = 7 rho`, `k2 = 2`,
`k3 = 2 rho - 0.2`. The sample a step produces stands for the interval the step covered, as an
averaged sample stands for its half-open window, so the haemodynamics integrate across
`$(t_k, t_{k+1}]$` with `$y_{k+1}$` held, in RK4 substeps of at most `MAX_SUBSTEP` = 10 ms.
They start at physiological rest whatever the network's initial state — the steady state for a
constant input need not exist when the input is negative — which is what warm-up is for (§4.7);
rest is an exact fixed point, so a silent input gives an exactly silent signal. A monitor's ring
holds what the transform passes on, so before `t = 0` it holds the signal at rest, zero.

Sampling interval and averaging window are **separate**: `dt` is the emit interval and `window`
(default `dt`) the length of the half-open interval averaged into each sample, both integer
multiples of the subnetwork `$\Delta$`, so windows may overlap or leave gaps. `align` places
that window relative to the emit time, as the lookahead `$T^{+}_{mon}$`: the sample labelled `t`
averages `$( t - T_{mon} + T^{+}_{mon},\; t + T^{+}_{mon} ]$`. `'causal'` is `$T^{+}_{mon} = 0$`
and the default; `'center'` is `$\lfloor (n_{window} - 1)/2 \rfloor \, \Delta$`, symmetric when
`n_window` is odd and half a step into the past when it is even; an explicit lookahead in ms is
also accepted. The count is `n_window` either way — a half-open interval of length
`$n \Delta$` holds exactly `n` grid points wherever it is placed.

Implementation: a ring buffer of the last `n_window` reduced samples per monitor, degenerating
to a plain accumulator when `window == dt` and `align` is causal. The ring is part of
`SimState` and addressed like the history, by absolute sample index; the average is taken only on
the step that completes a window (a `lax.cond` on the run-relative step index, which is never
batched). The accumulator needs no state at all: its windows tile the run and reach nowhere
before it, so it sums straight into its output row and the recording scan divides once at the
end. A lookahead does not enlarge the ring and defers nothing: no stage of the pipeline is acausal, so a window is emitted on the tick
`c` it completes and merely *labelled* `$c - T^{+}_{mon}$`. `align` is a labelling convention.
The sample count stays `$T / \Delta_{mon}$`; what moves is `Series.time`, which spans
`$(-T^{+}_{mon},\; T - T^{+}_{mon}]` — the run reports exactly the interval it can and never
extends past `T`, and labels reaching `T` are had by asking for `$T + T^{+}_{mon}$`. Labels may
be negative and, `$T^{+}_{mon}$` being a multiple of `$\Delta$` and not of `dt`, off the `dt`
grid. Windows reaching before `t = 0` are covered by warm-up where there is one (§4.7) and by
the repeated initial observable otherwise.

The smallest window is one sample, so `TemporalAverage` already covers the other two temporal
monitors: `Raw` is `dt = window = $\Delta$`, `Subsample` is `window = $\Delta$` at a coarser
`dt`. They exist as constructors that set those defaults, not as separate classes — one
averaging path, three names for it.

Monitors are an ordered list per subnetwork addressed by index. Output arrays are preallocated
when the plan is completed with `T` (§2), at which point `T / dt` is statically known. They
ride in the scan carry and are written with `dynamic_update_slice` on completion ticks rather
than stacked as scan outputs: a monitor `dt` is a multiple of its subnetwork `$\Delta$` but need not
divide the superstep, so the number of emits per superstep is not constant and there is nothing
of fixed shape to stack.

### 4.7 State, initial conditions and results

`SimState` is a pytree: per subnetwork the state `(n_nodes, d_x)`, the observable ring buffer
and the buffers of §4.4 and §4.8 derived from it, monitor states and, where §4.5 calls for
one, a PRNG key; plus the tick counter.

Initial conditions are passed as `init={subnetwork_name: ...}` — by name, as §1.5 asks, not as
a positional list — each entry an `(n_nodes, d_x)` array, a dict `{state_var: scalar or (n,)}`,
or `'zeros'`. `init=` and `state=` are alternatives; exactly one is given. **History is derived
by default**: the buffer is filled with `observe(init, theta)` repeated over the horizon, i.e.
the system is taken to have rested at that state. An explicit `(horizon, n_nodes, d_y)` array
may be passed instead to reproduce a specific past, as `simulate(init=..., history={name: array})`
alongside `init=` (a `state=` carries its own). It is in time order, the layout of §1.6: the last
entry is the sample at `t = 0`, the one before it at `t = -$\Delta$`, so the last entry is normally
the initial observable. The horizon it must match follows from the connections reading the
subnetwork, and a mismatch is reported with the expected shape. It is history only: monitor
rings still start from the repeated initial observable (through a monitor's transform at rest,
§4.6). `warmup=` integrates the network before
`t = 0` — the
practical way to shed the constant-history transient, and the only sensible way to reach a
consistent latent state for a trained model. What warm-up discards is the **output**, not the
monitors: they keep running and their state keeps integrating, so a stateful monitor arrives at
`t = 0` already past its own transient rather than starting cold, which for BOLD is the
difference between the first minute being hemodynamic settling and being signal. Warm-up is a
second scan, of its own statically known length, carrying the whole `SimState` — monitor states
included — but allocating no output arrays; that length is why `warmup` keys the plan alongside
`T` (§2). The two scans are separate jitted functions, each static only in its own length, so
changing the warm-up alone never recompiles the recording scan: a continuation
`simulate(state=..., T)` reuses the compilation of an earlier `simulate(init=..., T, warmup=W)`.

`simulate()` returns a `Result`: monitors differ in rate and channel count, so the output is
ragged. `res['cortex'][0]` is a `Series` with `.time` and `.data` of shape
`(n_samples, n_nodes, n_channels)`; subnetworks index by name or position, monitors by
position. `res.final_state` carries state, history and keys, and can be passed back as
`simulate(state=...)` to continue a run or to reuse one warm-up across a sweep.

### 4.8 Sparse connectivity

A whole-brain connectome is usually mostly empty — a density of a percent or less is ordinary
once tractography output is thresholded. A connection may therefore be given a sparse `$W^c$`,
and the runtime then does work proportional to the number of edges rather than to
`$n_{tgt} n_{src}$`.

The mathematics does not change. `$\sum_{j \in S(c)}$` over a `$w^c_{ij}$` that is zero for most
`$j$` is the same sum either way, so `modeling.md` needs no amendment and none of §4.1–§4.7
acquires a case. What changes is one gather and the arrays feeding it.

**Vocabulary.** An **edge** is a stored entry of `$W^c$` — a link between two nodes, not to be
confused with a `Connection`, which is one whole `$W^c$`. `nnz` is how many edges a connection
holds, and `K` is its **fan-in width**, the largest number of edges arriving at any one target
node. All three are code-level names with no counterpart in `modeling.md`'s notation, by the
paragraph above.

**What it buys, in order.** Not arithmetic. The delayed gather is memory-bound (§4.4), so the
saving tracks density fairly directly rather than disappearing behind throughput — but the first
thing sparsity buys is that the model fits at all. Per connection, `Params.delays`,
`Params.weights` and each of the prologue's per-phase offset matrices go from
`$n_{tgt} n_{src}$` entries to `$n_{tgt} K$`, which is `nnz` up to the padding: at
`$N = 10^4$` and a percent of density that is hundreds of megabytes against single-digit
megabytes, per connection, before the loop has run once. The
history buffer is untouched — it is indexed by node, never by edge — so the one structure here
that carries state is unaffected, and so are the buffers derived from it.

**The layout is fan-in-major.** `cols`, the prologue's offsets, and the weights are each
`(n_tgt, K)`, every target row padded out to `K` with zero-weight edges pointing at a valid
column — source node 0, at zero delay — the ELLPACK layout. The scan body is then `take_along_axis` over a `(n_tgt, K)` index
followed by a `sum` over `K`: the dense kernel of §4.4 with `$n_{src}$` replaced by `K`. Two
consequences, the second being the reason for the choice:

- **No scatter.** The alternative, an edge list plus `segment_sum` over a flat edge axis, buys
  tighter packing with a scatter-add — slower on GPU, and it makes the order of the coupling sum
  a property of the runtime rather than of the layout.
- **One kernel, not two.** Dense is the case `K = $n_{src}$` with `cols` the identity, so the
  coupling kernel is written once, as *gather `(n_tgt, K)`, reduce over `K`*, with `cols` an
  optional index that the dense path omits; a `Plan` flag picks the specialization. This is a
  claim about the code before it is one about performance. The dense and sparse paths must not
  become two implementations that drift, and this layout is what keeps them one — which is also
  why §7 settles the kernel's shape in M1, long before the sparse layout arrives.

The cost of a fan-in-major layout is fan-in variance, and connectomes have hubs: one target with
fan-in 5000 against a mean of 100 pads fiftyfold. `configure()` therefore reports the padding
ratio `$n_{tgt} K / \mathrm{nnz}$` and warns past a threshold (`PADDING_WARNING` in
`connectivity/sparse.py`, tenfold), with a `PaddingWarning` naming the target node that sets `K`
— or the declared bound, when that is what does. The standard remedy — a hybrid, fan-in-major for the first `K_0` edges of a row and an edge
list for the overflow — is deliberately not built: it is a second gather in the body, and
whether it pays for itself is a question for measurement on a real connectome rather than for
this document.

**`K` is a shape; the pattern is not.** Only the *shape* of a gather must be static; its
indices may be traced. So `K` sits in `Plan` as a Python integer while `cols` is an integer leaf
of `Params`, and swapping one connectome for another whose rows fit the same width recompiles
nothing. This is §4.4's rule about delays reaching a second quantity that looks structural and
is not: `K` is to a pattern what the horizon is to the delays. It carries the same consequence,
too. The bound must be **declared rather than discovered**, hence `max_fan_in=` on the
connection, defaulting to the widest row present at configure time and lying between that and
`$n_{src}$`; padding to it is by explicit zero-weight edges; and the check that a pattern fits
runs on the host. A sweep over thresholding levels needs nothing declared — a pattern
thresholded harder has no row wider than the one it came from — while one over subjects
declares the widest row among them.

The bound is on `K` rather than on `nnz` because `K` is what the layout specializes on: a pattern
of no more edges than the configured one still does not fit if one of its rows is wider, and an
edge-count bound could only guarantee a fit at `K = min(max_nnz, n_src)` — padding a sparse
connectome out to dense width. `nnz` itself is no shape anywhere in the runtime.

**Overrides.** `simulate(parameters=...)` takes a sparse connection's per-edge quantities
**edge by edge**: `weights` as an `(nnz,)` array in canonical order (the order of a canonical CSR
matrix's `.data`), and `delays` / `lengths` the same way, or as a matrix read on the edges —
dense, or sparse storing every edge, as at declaration. These may be traced, so `grad` and
`vmap` reach the weights on the support. A new *pattern* is a scipy sparse `weights`: it is
canonicalized and laid out on the host, checked against `K`, and has the declared `delays` /
`lengths` read on its own edges — which is where `max_delay` is checked again, since a tract off
the old support may be on the new one. It is concrete only: a traced pattern (a `vmap` over
subjects) would need the layout built in the prologue by a scatter, with the declared `K` the
only protection against an edge silently dropped, and is rejected with a `NotImplementedError`
until that is built. A connection keeping static delays (`ceil` / `nearest`) keeps its pattern
too, since its delays are laid out on it in the plan. Nothing switches between the paths: a
dense connection rejects a sparse override, and a sparse one a dense `weights`, whose entries off
the support would otherwise be dropped without a word.

**The support is the stored pattern, explicit zeros included.** Dropping a stored zero would
change the pattern, possibly `K`, and the meaning of every `(nnz,)` override — and a user
sweeping a weight up from zero needs the edge to be there before it is nonzero. *Stored* therefore means *present*. A sparse
`$W^c$` is canonicalized on the host (duplicate entries summed, indices sorted by column within
a row) but never pruned; canonical order is what makes the plan deterministic and what makes
permuting the input triples a bitwise no-op (§6). Duplicates are summed in order of value, so
that their floating-point sum does not depend on the order they were given in either.

`lengths` and `delays` are read **on `$W^c$`'s support**, which is what tightens the horizon in
§4.4, and the `ceil` / `nearest` causality check looks there too, so neither a pair carrying no
weight nor the padding can fail it. A dense `lengths` with a sparse `$W^c$` is the common case
and is fine. Two sparse matrices must agree, or `lengths`' support must contain `$W^c$`'s;
anything else is a `ConfigurationError` rather than an implied zero delay. A sparse `lengths`
with a dense `$W^c$` is one too: dense stores every pair.

**Nothing switches silently.** A dense matrix gets the dense path, a sparse one the sparse path,
and `configure()` does not measure a density and choose. Choosing would make performance
unpredictable from the script, and — because the two paths reduce in different orders — would
make results depend on where a threshold sat. Same reasoning as `bridge=` being mandatory rather
than inferred.

**Reducing the buffer ahead of the gather.** `$\pi^c_{src}$` is linear and commutes with the
resampling (`modeling.md`, §Bridging), so a source's observables can be reduced to one scalar
per node *once per source step*, and the gather then moves `$d_y$` times less data. Dense, that
is a modest saving beside the index traffic; sparse, the gather is most of the cost, so it
scales the whole win by `$d_y$`. The reduced signal depends only on the source and
`$\pi^c_{src}$`, so it is a derived ring buffer per (source subnetwork, distinct
`$\pi^c_{src}$`) — keyed exactly as §4.4's windowed-mean buffer is keyed by (source, `$T_w$`),
and composing with it rather than competing: one buffer per (`$\pi^c_{src}$`, `n_w`), the
windowed mean reduced. Both paths read these buffers — one kernel — and the arithmetic is the
same as reducing at the read, term by term in the order the ports are named, only done once.

**What it forecloses.** `grad` with respect to `$W^c$` now lives on the support: the pattern is
structural, so there is no gradient off it. That is the right semantics for a fixed connectome
and the wrong one for learning a connectome from scratch — which remains available, at dense
cost, by passing a dense matrix.

**Delay bucketing stays out.** The standard alternative to a per-edge gather in a delayed
network is to group edges by delay tick and do one sparse matrix–vector product per distinct
delay against a single history slice. Sparsity does not decide this; §4.4 does. The buckets are
a function of `$D^c$`, which is dynamic, so they cannot be built at configure time. They could
be for the `ceil`/`nearest` connections that keep static delays, and that is not enough of the
design to justify a third gather.

---

## 5. Simulation loop

**Time grid.** `$\Delta$` is stored as an exact `Fraction`, so divisibility is decided exactly
rather than by tolerance. A user-supplied float is read as the decimal it looks like —
`Fraction(str(dt))`, so `0.1` becomes `1/10` and not the binary `0.1000000000000000055…`,
against which `0.3` would fail to be an exact multiple; a `Fraction` or `Decimal` may be passed
directly.

`dt_base` is the **smallest** `$\Delta$`, and every step must be an integer multiple of it:
`$\Delta_i = m_i \cdot \mathrm{dt\_base}$`. Deliberately not the gcd — a gcd rule would accept
`$0.3$` alongside `$0.7$` and invent a base tick on which nothing ever fires, whereas requiring
a multiple of the fastest step keeps the fastest subnetwork firing on every tick and makes
commensurability a check the user can actually fail. All bookkeeping downstream is in integer
base ticks (§4.4).

The scan body is one **superstep** of `L = lcm(m_i)` base ticks. Which subnetwork fires on which
tick is statically known — the firing set at tick `p` is `{S : p mod m_S == 0}`, a compile-time
constant — so the body is straight-line code with no `lax.cond` anywhere, and the phase a
prologue matrix is indexed by is a Python integer. It holds `$\sum_S L / m_S$` subnetwork-step
blocks, which is a **compile-time** cost and not a runtime one: the fast subnetwork takes
`T / dt_base` steps over the run either way, and `L` only fixes how many of them are distinct
code rather than scan iterations.

Mutually prime `$m_i$` blow `L` up — `$m = \{1, 7, 11, 13\}$` gives `L = 1001` — and XLA compile
time grows superlinearly with it. Past a limit on `L`, a module constant of order 1024 that
admits every rate combination anyone actually wants (`MAX_SUPERSTEP` in `network/schedule.py`), `configure()` **rejects** rather than
falling back: a `RateError` naming the two steps and asking for one to be made a multiple of the
other. Such a combination is a modeling accident in this domain, and the min-`$\Delta$` rule
already pushes steps towards dividing each other; the one `$\Delta$` a user cannot change is a
trained model's intrinsic `dt`, so the rule points them at adjusting the other. The rolled
alternative — one base tick per scan iteration with `lax.switch` on the phase — is documented
here rather than shipped, because it is a second implementation of the loop, and its phase would
arrive batched under a `vmap` over `SimState`, degenerating the switch into evaluating every
branch.

**Dtype.** Time is integer, as above. States and observables follow the JAX default; x64 is
worth enabling for the convergence tests of §6, where float32 otherwise puts a floor under the
error being measured.

**Prologue.** Ahead of the scan, `Params` is turned into the per-connection gather offsets and
bridge weights (§4.4). Once per call, so it is invisible next to the loop.

**One subnetwork step**, computing `$x_{k+1}$` from `$x_k$`:

```
1  gather delayed source observables (bridge applied) for each connection,
     one (n_tgt, K) gather per connection with K = n_src on the dense path (§4.8)
2  pre-coupling, weights, sum over couplings per input port
3  h_post per port; then input noise (discrete-time only)
4  step: x <- stepper(dynamics, x, theta, u_of, dt, sigma, eta); state noise enters here
     u_of is a callable of stage time; v1 returns the same u for every stage
5  y = observe(x, theta); push into the ring buffer, advance the pointer
6  feed monitors; write to output arrays on emit ticks
```

**Ordering.** Every subnetwork firing on a tick reads the incoming `SimState`, so results do
not depend on the order subnetworks were declared in. No assumption about within-tick order is
needed for the multi-rate case either: the look-ahead sample a fast step interpolates against
was written on an earlier tick. The floating-point sum over a port's couplings (step 2) has a
fixed order too, and it does not involve the subnetwork list either: the target's own
intra-connections, then those declared through `Network.connect`, each in declaration order.

**Inputs are frozen across a stepper's stages.** `u` is computed once per step and held across
the internal stages of Heun or RK4. Holding it fixed costs the coupling term the same order a
Lie splitting would, first, so a multi-stage stepper does not keep its order under instantaneous
coupling. This is a property of cross-node coupling as such, not of how nodes are distributed
over subnetworks: intra- and inter-subnetwork connections are the same mechanism (§1.4) and are
frozen alike, so a single subnetwork with intra-connections loses the order just as a split one
does. Delayed coupling need not suffer this: at the stage times the input is already determined,
from history when the delay exceeds the reader's step, or from the interpolant in the slow→fast
case. The `Stepper` protocol
therefore takes `u` as a **callable of stage time** rather than an array, so per-stage
evaluation can be added without changing the interface. v1 evaluates it once.

**Known limitation.** Reading a fast subnetwork from a slow one is the dominant multi-rate
error: a slow step over `$[t, t + \Delta_{slow}]$` is driven by whatever the bridge returns at
the left endpoint — for `mean`, the natural anti-aliasing choice here, an average over the
*preceding* window. That is an `$O(\Delta_{slow})$` error with no cheap fix (the remedies are
predictor–corrector sweeps, waveform relaxation, or fastest-first ordering for that pair).
Documented, not solved, in v1.

---

## 6. Testing strategy

- **Steppers.** Linear ODE against the matrix exponential; measured convergence order of each
  stepper in isolation.
- **Delays.** A single delayed linear node against a reference DDE solution; phase relations
  of a delayed oscillator pair.
- **Dynamic delays.** Delays supplied through `Params` reproduce bitwise the same delays baked
  in as constants; `vmap` over conduction velocity matches a Python loop over the same
  velocities; `grad` of a scalar cost with respect to velocity through a `linear` bridge
  matches a finite difference, and is identically zero through `floor`; a delay exceeding the
  declared `max_delay` is caught on the host path, and the tick representation resolves
  `$\tau = 5.0$` against `$\Delta = 0.1$` to the exact grid point.
- **Zero-delay coupling has no lag.** Two subnetworks at one rate with zero delay must match the
  same nodes placed in a *single* subnetwork with the same links as intra-connections — to
  round-off, and for every stepper including `rk4`. Splitting changes nothing here: intra and
  inter connections are one mechanism (§1.4) and `u` is frozen per step either way, so a
  difference beyond round-off is an off-by-one in the history read. Not bitwise: the merged
  subnetwork sums each target's sources in one reduction, the split pair reduces each block and
  adds the two, and the two summation orders differ by a few ulp.
- **Coupling costs a multi-stage stepper its order.** Measured against an *external* reference
  whose coupling sits inside `dfun`, and is therefore re-evaluated at each RK stage: hwbs agrees
  to round-off for `euler`, and to first order for `heun` and `rk4`. That is the frozen-input
  limitation of §5, and it belongs to cross-node coupling as such — an intra-subnetwork link
  degrades the order exactly as an inter-subnetwork one does. Keeping this separate from the
  test above is the point: the first is a correctness check that must hold to round-off, this
  one is an accuracy measurement that must not.
- **Sparse connectivity.** Three bitwise assertions pin it. A sparse connection at full
  density — every entry stored, so `K = $n_{src}$` and the columns are the identity — equals the
  dense path exactly, which is the assertion that §4.8 is one algorithm and not two. The
  per-edge gather offsets equal the dense offset matrix restricted to the support: integer
  arithmetic, and where a multi-rate off-by-one would surface. And permuting the input
  `(row, col, value)` triples changes nothing, which is what the host-side canonicalization is
  for. Two further comparisons are *not* bitwise and must not be written as though they were:
  dense against sparse on a genuinely sparse pattern, and a pattern padded to a larger
  `max_fan_in` against the unpadded one — a different `K` is a different reduction tree, so both
  are round-off measurements. Separately, and exactly: the horizon is a maximum over the
  support, so a long tract carrying no weight does not enlarge the buffer; and a pattern or
  per-edge values given through `simulate(parameters=...)` equal, bitwise, the network declared
  with them, the pattern recompiling nothing — a stored zero among the edges, swept up from
  zero.
- **Order independence.** Permuting the subnetwork list changes nothing, bitwise — with noise
  on, which is the case that actually tests the key derivation of §4.5.
- **Bridges.** At the default `$T_w = \Delta_{tgt}$`, `mean` windows tile the source samples
  exactly — every sample in exactly one window, none twice — while a non-default `$T_w$` is
  checked against an offline average instead; `floor`/`ceil`/`nearest` agree on-grid and
  bracket correctly off-grid.
- **Noise.** OU process mean and variance against analytic values; **`$\Delta$`-invariance of
  the stationary variance**, which is what catches a `$\sqrt{\Delta}$` scaling error; input
  noise, conversely, must scale per step. On a discrete AR recursion the three sources of a
  discrete subnetwork — state noise, input noise and the model's own draw — add their per-step
  variances, which is what shows that each consumer has a key of its own. On OU each stochastic scheme is a linear recursion
  `$x' = a x + b\,\mathrm{d}W$` whose stationary variance `$\Sigma^2 \Delta b^2 / (1 - a^2)$` is
  exact for the scheme; at a coarse step it tells a Heun corrector sharing the predictor's
  increment from one drawing its own, which is the once-per-step rule of §4.5.
- **Monitors.** A temporal average equals the offline average of a raw monitor over the same
  window, including `window != dt` and including `align='center'`, where the offline reference
  is what catches an emitted sample being labelled at the window's end instead of its reference
  point; a centered monitor's labels tile the chained runs below with no gap and no overlap.
  BOLD, driven by what a raw monitor records, against an independent solution of the
  Balloon–Windkessel equations in their original variables, to tight tolerance, with and without
  substeps; the response to a brief pulse has the canonical shape — a peak seconds later, an
  undershoot, a return to rest; and a `Bold` window is the offline average of the BOLD signal,
  rest before `t = 0`.
- **Warm-up and chaining.** `simulate(T=2T)` equals `simulate(T)` followed by
  `simulate(T, state=res.final_state)`, noise stream included, and a shorter run is a prefix of a
  longer one. The noise block size changes nothing, bitwise, whether a run is whole blocks, one
  short block, or blocks and a remainder; nor does a faster subnetwork that renumbers the base
  ticks. And `simulate(T, warmup=W)`
  equals `simulate(T=W)` with its result thrown away followed by `simulate(T, state=...)` —
  monitor states included, which is the assertion that pins warm-up to *output discarded,
  monitors not disabled*.
- **Trained models.** Files exported by ndsr with random weights, one per cell and observation
  function (`tests/data/trained/`, written by `scripts/export_test_models.py`), each reproducing
  its float64 reference rollout to round-off: that pins the reading of every array, the scaling
  and the output transforms against an independent implementation. Each rule of
  `trained_model_format.md` §6 broken once in an otherwise valid file, and rejected with the
  entry named. In a network: a `deterministic_rnn` without inputs reproduces its reference, and
  an RSSM's normals are those of its consumer key, as for the other noise; `grad` and `vmap` over
  `$\theta$` reach the model through `simulate(parameters=...)`.
- **JAX contracts.** Through `simulate(parameters=...)` itself: an override equals, bitwise,
  the network declared with that value — `$\theta$`, weights, delays on and off the grid, lengths
  and velocity, both noise amplitudes; overrides recompile nothing; `vmap` over velocity,
  parameters, initial conditions and keys matches a loop to round-off (batching may change how
  XLA fuses a reduction); `jit` around `simulate` works, and a traced delay snaps to the grid as
  a concrete one does; `grad` with respect to velocity, `$\theta$` and `$\Sigma$` matches a
  central difference.

---

## 7. Implementation stages

| Stage | Content |
| --- | --- |
| M0 | `timegrid`, model protocols, linear + Wilson–Cowan models, Euler/Heun, one subnetwork, no delays, raw monitor, `Result` |
| M1 | observable ring buffers, intra-subnetwork delays through the runtime prologue (§4.4), `Connection` and `Coupling` with `Direct`, the coupling kernel in its `(n_tgt, K)` form (§4.8) at `K = n_src`, port config (`h_post`), `TemporalAverage` |
| M2 | state noise, stochastic steppers, PRNG threading |
| M3 | several subnetworks at a **common** rate; `Network.connect`; order-independence and zero-lag tests |
| M4 | multi-rate schedule, superstep, all bridges, windowed-mean buffers |
| M5 | discrete-time and ANN models: `DiscreteModel`, RSSM loader, input noise, warm-up-based latent init |
| M6 | BOLD monitor, further couplings, `simulate(parameters=...)`, velocity sweeps and delay gradients, `grad`/`vmap` hardening |
| M7 | sparse connectivity (§4.8): canonicalization, the fan-in layout and its padding, `max_fan_in`, support-restricted horizon, `$\pi^c_{src}$`-reduced source buffers |
| M8 | trained models (`trained_model_format.md`): the reader, `DeterministicRNN`, the RSSM rewritten to the format, `load`; a probabilistic `$F$` taking `eps`, drawn in blocks |

M0–M3 give a usable single-rate simulator and should have a solid test suite before M4, which
is where the actual novelty — and most of the risk — sits.

M7 is last without being a risk to anything before it, because M1 has already fixed the shape of
the coupling kernel for both paths (§4.8): M7 supplies a layout and the host-side machinery
around it, not a second gather. The ordering is deliberate in the other direction too — the
bitwise dense-versus-sparse test of §6 needs the dense path to be trustworthy first.
