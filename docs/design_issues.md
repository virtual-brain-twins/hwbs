# Open design issues

Design questions that came up while using hwbs and were deferred. An entry records what was
found, what the normative documents say, the options considered and what has been decided so
far. Fixing an issue that touches `modeling.md` or `usage_sketch.py` changes a normative
document, so it needs the user's decision first.

| # | Issue | Status |
| --- | --- | --- |
| 1 | [`set_state_noise` reads a name as an input port first](#1-set_state_noise-reads-a-name-as-an-input-port-first) | Done: option A |
| 2 | [No public way to compile a simulation before running it](#2-no-public-way-to-compile-a-simulation-before-running-it) | Deferred |
| 3 | [Per-step cost on CPU: delayed coupling and noise draws](#3-per-step-cost-on-cpu-delayed-coupling-and-noise-draws) | Noise: done. Coupling: deferred |
| 4 | [Coloured input noise needs an auxiliary subnetwork](#4-coloured-input-noise-needs-an-auxiliary-subnetwork) | Deferred |

---

## 1. `set_state_noise` reads a name as an input port first

**Status:** done, option A (see *Resolution* below). Raised 2026-10-26, while writing
[examples/03_reduced_wong_wang.ipynb](examples/03_reduced_wong_wang.ipynb).

The rest of this entry describes the state before the change.

### What was found

The reduced Wong–Wang model in example 03 had an input port named `S` (the coupling term),
following TVB, where the coupling variable is named after a state variable. The input enters
inside the firing-rate function, so the port is not additive. With that port name,
`set_state_noise('S', sigma=...)` raises instead of putting noise on the state variable `S`.
The notebook works around this by naming the port `coupling`.

### How it works now

A model declares three name lists, and one name may appear in several of them:
`state_vars`, `input_ports` and `output_ports`. It also declares `additive_ports`, a map
from each input port that enters its state equation as a plain `+ u` term to that state
variable.

`set_state_noise(name, sigma)` sets one diagonal entry of Σ, the diffusion coefficient of a
state variable. It resolves `name` to a state variable as follows
([`noise.state_variable`](../src/hwbs/noise.py)):

1. If `name` is an input port, the port must be in `additive_ports`, and the noise goes on the
   state variable it feeds. A non-additive port is an error.
2. Otherwise, if `name` is a state variable, the noise goes on that variable.
3. Otherwise it is an error.

This is specified in [modeling.md](modeling.md) §Summary of the noise handling, under
*Addressing*, and in [usage_sketch.py](usage_sketch.py), in the comment on input ports and in
the RSSM example. [design.md](design.md) repeats it. `additive_ports` exists only for this
lookup; nothing else reads it.

### The problem

The input port wins, so a non-additive input port with the same name as a state variable
hides that variable completely: the call fails, and no other name reaches the variable. This
happens whenever a model follows TVB and names a nonlinearly coupled input after a state
variable:

- reduced Wong–Wang, with input port `S`: `set_state_noise('S')` fails;
- Jansen–Rit as written in example 01, with input port `y1`: the state `y1` cannot get noise
  at all. Nobody tried, so this went unnoticed.

The workaround is to rename the port. That works, but a model author has to know a rule of
the noise API to choose a port name.

The port route adds little. Noise is defined on state variables: Σ is diagonal over
`state_vars`, and `modeling.md` puts continuous-time noise in the state equation on purpose.
An additive port helps as a handle only when its name differs from the name of the state it
feeds. The library models (`WilsonCowan`, `Linear`) name their ports after their states, and
latent-state models such as the RSSM have no additive ports and already use state names.

### Why `set_input_noise` is separate, and should stay so

Input noise is a different quantity, not another route to state noise
([modeling.md](modeling.md) §Summary of the noise handling):

| | State noise, `set_state_noise` | Input noise, `set_input_noise` |
| --- | --- | --- |
| Enters | the state equation, `dx = f dt + Σ dB` | the input, `F(x, θ, h_post(I) + σ_in η)` |
| Amplitude | diffusion coefficient, [state]·ms^-1/2, scaled by √dt in the stepper | per step, in the port's units, no √dt |
| Indexed by | state variable | input port |
| Models | continuous- and discrete-time | discrete-time only |

Input noise is discrete-time only because a continuous-time model generally uses its input
nonlinearly, and the SDE formalism gives a nonlinear function of white noise no meaning. A
trained discrete-time model needs it because its latent states mean little, while its inputs
are what it was trained on. Merging the two methods would let a name decide which kind of
noise is applied, which is the overloading problem above, made worse because the two kinds
differ in units and scaling.

### Options

| Option | Change | For | Against |
| --- | --- | --- | --- |
| **A. State variables only** | `set_state_noise` takes a state variable; `additive_ports` is removed | One meaning, nothing hidden, one less model declaration; each noise method addresses one namespace | Changes `modeling.md` and `usage_sketch.py`; the sketch's `set_state_noise('e', ...)` keeps working, since `e` is a state variable |
| **B. State variable first** | Swap the lookup order | Fixes the hiding; keeps the port route | One argument still has two meanings; surprising when a port is named after a different variable than the one it feeds |
| **C. Explicit keyword** | `set_state_noise(state='S', ...)` or `(port='iL4E', ...)` | Never ambiguous | More to type; keeps `additive_ports` for a rarely used feature |
| **D. Fall through when invalid** | A non-additive port falls back to the state variable of the same name | Smallest change to the documents | A rule with an exception; the overloading stays |

**Recommendation: A.** It matches the mathematics, since noise is on state variables, and it
removes both the lookup order and `additive_ports`. Model authors could then name input
ports freely, and example 03 could go back to an input port named `S`.

### If A is chosen

- `modeling.md`: rewrite *Addressing* so that state noise is set per state variable and input
  noise per input port.
- `usage_sketch.py`: the comment on input ports ("they also serve as handles for state
  noise") and the RSSM comment on `set_state_noise('z0', ...)`.
- `design.md`: the model protocol (`additive_ports`) and the section on noise addressing.
- Code: `noise.state_variable`, `ContinuousModel`/`DiscreteModel` and their validation in
  `models/base.py`, the library models, `RSSM`, and `network/parameters.py`, which resolves
  the `state_noise` names given to `simulate(parameters=...)`.
- Tests on addressing state noise through a port.
- Example 03: rename the input port back to `S` and drop the explanation.

### Resolution

Decided 2026-11-24: option A, with Σ kept diagonal. What is lost was weighed first: only port
names as aliases of state variables (every library model's port had the name of the state it
fed), and the declaration that a port enters `f` as a plain `+ u`.

What changed:

- **Addressing** ([noise.py](../src/hwbs/noise.py)): `set_state_noise(name)` and
  `simulate(parameters={...: {'state_noise': ...}})` take a state variable and nothing else; any
  other name is a `PortError` listing the state variables.
- **Models**: `additive_ports` is gone from both protocols, from `validate_model`, and from
  `WilsonCowan`, `Linear` and `TrainedModel`. `TrainedModel` no longer rejects an input named
  like a state variable, since that name is no longer ambiguous.
- **Documents**: `modeling.md` *Addressing*, the two comments in `usage_sketch.py`, design.md
  §4.1, §4.5 and its vocabulary, and the `additive_ports` row and the name-clash rule of
  trained_model_format.md §10.
- **Tests**: the `additive_ports` validation cases and the port-route tests are gone. A port
  named like a state variable now leaves that variable reachable, in `test_noise.py` and for a
  trained model. The check that `WilsonCowan` and `Linear` take their input as a plain `+ u`
  stays, without the declaration.
- **Examples**: `additive_ports` is dropped from the models of examples 01–04, and example 03's
  input port is named `S` again.

---

## 2. No public way to compile a simulation before running it

**Status:** deferred, pending more use cases. Raised 2026-10-26, while timing
[examples/03_reduced_wong_wang.ipynb](examples/03_reduced_wong_wang.ipynb).

### What was found

To time hwbs against TVB, example 03 calls `net.simulate()` twice and reports both: the first
call compiles, the second reuses that compilation. Nothing in the API compiles without also
running. For a long run, or for a benchmark that should separate the two costs, the first run
is wasted work.

### How it works now

- `net.configure()` and `net.configure(T=..., warmup=...)` work on the host only: they
  validate, resolve names, build the schedule and the plan, and cache the plan on `(T, warmup)`.
  They do not trace or compile anything.
- The XLA compilation happens on the first `simulate()`. The entry points are the jitted
  `loop.record` and `loop.advance` ([runtime/loop.py](../src/hwbs/runtime/loop.py)), with the
  plan as a static argument, so JAX's own jit cache keeps the compiled code for each plan and
  each set of argument shapes and dtypes. Later calls with the same `T` and `warmup` reuse it,
  and so do the values passed through `simulate(parameters=...)`, which are traced.
- [usage_sketch.py](usage_sketch.py) labels `net.configure()` "Compile step". In the sketch this
  means building the plan, not compiling with XLA, but a reader can take it the other way.

### The workaround

`simulate` works inside `jax.jit`, so JAX's ahead-of-time API compiles it on its own. Tested on
the network of example 03, 76 nodes for 10 s on CPU:

```python
run = jax.jit(lambda key: net.simulate(init=init, history=past, T=T, key=key))
compiled = run.lower(jax.random.key(0)).compile()   # compiles only: 0.24 s
res = compiled(jax.random.key(1))                    # runs only: about 0.18 s
```

The result is bitwise equal to `net.simulate(..., key=0)`. The workaround has limits:

- Whatever should change between calls without recompiling must be an argument of the jitted
  function. The key must be given as `jax.random.key(seed)`; an integer seed is not accepted
  inside the trace.
- `T` and the network structure are fixed into the compiled function, and so are `init` and
  `history` when they are captured from the enclosing scope, as above.
- A plain `net.simulate()` afterwards does not reuse this compilation: an AOT executable is not
  entered into the jit cache.
- A run through this executable took about 0.18 s, against 0.14 s for a second plain
  `simulate()`. Not investigated.

For comparison, the first plain `simulate()` took 0.75 s. That covers building the plan,
tracing, compiling and one full run.

### Options

| Option | Change | For | Against |
| --- | --- | --- | --- |
| **A. Document only** | Keep the API; document the warm-up call and the AOT recipe; reword "Compile step" in the sketch | No new API | The first run's cost stays; users must know JAX's AOT API |
| **B. `configure(T=...)` compiles** | With `T`, `configure` also lowers and compiles `record` (and `advance` for a warm-up) for the abstract shapes of params and state, stores the executables with the plan, and `simulate()` calls them | Matches the sketch's "Compile step" and "only moves that work earlier"; no new method | `simulate()` gains a second dispatch path. Under an outer `jit`/`vmap` it must fall back to the plain jit path. The stored executables are specific to dtype (x64) and device |
| **C. A compiled-simulation object** | e.g. `sim = net.compile(T=...)`, then `sim(init=..., key=..., parameters=...)` | Explicit; the compiled object can be reused and passed around | New public API in `usage_sketch.py`; a second way to run a simulation |

**Recommendation: B**, if the cost of the first call turns out to matter in practice. It
gives `configure(T=...)` the meaning its comment in the sketch already suggests, and it adds no
method. Otherwise A, with the sketch's wording fixed. To decide, check how often a
compile-only step is needed outside benchmarks: long runs, cluster jobs that compile once and
run many times, and sweeps.

---

## 3. Per-step cost on CPU: delayed coupling and noise draws

**Status:** the noise part is done, by drawing noise in blocks with a counter-based key (see
*Resolution* below). The coupling part (option C) is deferred. Raised 2026-10-26, while timing
[examples/04_tvb_backends.ipynb](examples/04_tvb_backends.ipynb).

### What was found

In example 04, the noisy 2000 ms run (200,000 steps of stochastic Heun, 76 nodes, delays up to
7675 steps) takes 5.9 s in hwbs once compiled. TVB's Numba kernel `NbMPRBackend` takes 4.3 s,
including generating and compiling the kernel. hwbs is therefore slower than the Numba kernel
on small networks with small steps. Example 03 didn't show this: at `dt = 1` ms its runs have
few steps.

### Measurements

The network of example 04, 200 ms, on CPU, x64. The table gives the time per step, as the best
and the median of 5 runs after a warm-up call. The hand-written scan is the same Heun step with
a frozen delayed input, a ring buffer of `r` and a `(76, 76)` gather, written directly in
`jax.lax.scan` as a baseline.

| Case | Best, µs/step | Median, µs/step |
| --- | --- | --- |
| hwbs, no noise | 14.5 | 18.2 |
| hwbs, no noise, uncoupled | 0.6 | 0.8 |
| hwbs, no noise, `TemporalAverage` at 1 ms instead of `Raw` | 18.8 | 21.3 |
| hwbs, noise | 31.8 | 33.8 |
| hwbs, noise set to 0 through `simulate(parameters=...)` | 28.5 | 32.0 |
| Hand-written scan, no noise | 18.3 | 25.6 |
| Hand-written scan, noise | 49.1 | 57.9 |

Timings on this machine vary by 10–30 % from run to run. The script is not kept in the
repository.

What the numbers show:

- **hwbs adds little overhead of its own.** Without coupling a step costs 0.6 µs, and the coupled
  network is no slower than the hand-written scan. The schedule, the monitors and the ring
  buffers cost little.
- **The delayed coupling dominates without noise:** about 14 µs per step for 5776 delayed reads.
  That is the cost of XLA's gather on CPU, and the hand-written scan pays it too. The horizon
  doesn't matter: earlier runs at 2, 20 and 200 mm/ms, with horizons from 7677 down to 79,
  cost 19–29 µs per step with no trend.
- **Drawing the noise adds about 15 µs per step**, for 152 normal values and one key split. The
  hand-written scan pays more. Switching JAX's PRNG from the default `threefry2x32` to `rbg` or
  `unsafe_rbg` changed this by less than the run-to-run variation.
- **Noise set to zero is still drawn.** This follows from the design.

### How it works now

- Whether a subnetwork draws is static, decided by the spec: `set_state_noise` or
  `set_input_noise` was called, or the model is stochastic
  ([design.md](design.md) §2: "What is static stays with the spec: whether a subnetwork draws").
  The amplitude `sigma` is a traced leaf of `Params`, so `simulate(parameters=...)` can change
  it, zero included, without recompiling. A zero amplitude therefore can't remove the draw, and
  the key stream stays the same whatever the amplitude.
- Every step splits the subnetwork's key and draws one normal value per node and noisy state
  variable ([runtime/kernel.py](../src/hwbs/runtime/kernel.py),
  [integrate/stochastic.py](../src/hwbs/integrate/stochastic.py), design.md §4.5 *Keys*). On
  CPU, that is a few small XLA operations per step whose fixed cost dominates at this size.
- design.md §4.5 states that "nothing is a function of the tick counter": the key rides in
  `SimState`, so chained runs and warm-up continue the stream without bookkeeping. The bitwise
  tests rely on this: chained runs equal one long run, noise included.

For comparison, `NbMPRBackend` generates all of a run's noise with NumPy in one call before it
starts, and its kernel only reads it.

### Options

| Option | Change | For | Against |
| --- | --- | --- | --- |
| **A. Document only** | State the costs; for runs without noise, build the network without `set_state_noise` rather than zeroing `sigma` | No change | Noise stays about half of a step's cost on CPU for small networks |
| **B. Draw noise in blocks** | Draw the noise for many steps at once, e.g. one `(K, n, d)` array per block of `K` steps, outside the per-step body | Amortizes the fixed cost of the draw, as Numba's kernel does | Changes the noise stream for a given seed. To keep chained runs equal to one long run, a step's noise must not depend on where blocks start. That needs either noise as a function of the step index (`fold_in(key, k)`, against design.md §4.5's "nothing is a function of the tick counter") or blocks aligned with the points where a run can be split |
| **C. Make the coupling gather cheaper** | e.g. group the source reads by delay, or use another layout for the dense case | Attacks the larger cost | The hand-written baseline is no faster, so gains are uncertain; a GPU may change the picture, and it hasn't been measured |

**Recommendation: A for now**, and B if long noisy CPU runs of small networks turn out to be a
real use case. B is the change with a predictable gain, but it touches the reproducibility
guarantees, so it needs a decision on how a step's noise is identified. C first needs a
profile of the gather, and a measurement on GPU.

### Resolution of the noise part

Decided 2026-10-26: option B, with the noise of a step made a function of its key and its index,
so that the chained-run guarantee could stay. Two measurements on the hand-written scan led
there:

- **Blocks pay off.** Drawing the noise of 10 steps at once cut its cost from about 21 to about
  3 µs per step.
- **A counter costs nothing extra.** Drawing step `j` with `fold_in(key, j)` cost the same as one
  key split per block, and unlike the split it makes the noise independent of the block size and
  of where a run is split.

Relaxing "chained runs equal one long run" was considered and found unnecessary. TVB's
`NbMPRBackend` gives up more: it draws a run's noise in one array whose layout depends on the
run length, so a shorter run is not even a prefix of a longer one, and it cannot continue a run.
Lengthening the single-rate superstep was also measured, and gained nothing: the loop's own
overhead is small, and the cost lies in the operations inside a step.

What changed:

- **Keys** ([noise.py](../src/hwbs/noise.py), design.md §4.5 *Keys*): a subnetwork's key stays
  as it is over a run. It is split once into one key per consumer, and step `j` draws with
  `step_key(k, j)`, which folds `j` in as two 32-bit words. `j` is counted on the subnetwork's
  own grid, so a faster subnetwork elsewhere doesn't renumber it. This replaces design.md's
  "nothing is a function of the tick counter".
- **Loop** ([runtime/loop.py](../src/hwbs/runtime/loop.py)): an outer scan over blocks of
  `noise_block` supersteps, then one shorter block for the remainder. Each block starts with
  one draw of all its state and input noise. A probabilistic `F` still gets its key per step.
  (Since M8 it takes standard normals instead, drawn in the same blocks: design.md §4.1, §4.5.)
- **Steppers** ([integrate/](../src/hwbs/integrate/)) receive the step's standard normals `eta`
  in place of a key, and still apply the `sqrt(dt)` scaling and the stage sharing themselves.
  This departs from the proposal in one point: the proposal had each stepper declare how many
  normals it needs. Every v1 scheme needs exactly one per state entry and step, so that
  declaration was left out until a scheme needs more.
- **Block size** (`noise.block_size`, stored in `NetworkPlan`): about 1024 normals a block,
  bounded to between 8 and 64 supersteps, and to at most 2^22 normals. The block size changes no
  result.
- **Tests:** the block size changes nothing bitwise, in a single-rate network and in a
  two-rate network with all three noise sources; a shorter run is a prefix of a longer one; and
  a faster subnetwork that renumbers the base ticks leaves the noise unchanged. The two tests
  that pinned the old key derivation were rewritten for the new one.

Time per step after the change, best of 5, MPR model, noise on, by noise block size:

| Case | CPU, block 1 | CPU, block 8 | GPU, block 1 | GPU, block 64 |
| --- | --- | --- | --- | --- |
| 76 nodes, coupled (example 04) | 34.8 µs | 15.7 µs | 34.9 µs | 27.2 µs |
| 76 nodes, uncoupled | 12.8 µs | 2.8 µs | 18.3 µs | 13.0 µs |
| 1000 nodes, uncoupled | 70.0 µs | 44.5 µs | 30.8 µs | 26.9 µs |

Example 04's noisy run went from 5.9 s to 3.3 s, now faster than `NbMPRBackend` (4.8 s). Every
seed gives a different realization than before the change.

---

## 4. Coloured input noise needs an auxiliary subnetwork

**Status:** deferred; the workaround is accepted for now. Raised 2026-10-27, while planning the
reproduction of wbs's `WholeBrainModel.ipynb` with a trained model
([trained_model_format.md](trained_model_format.md)).

### What was found

The wbs whole-brain model drives every region's input with Ornstein–Uhlenbeck noise, updated
per step as `x <- 0.99 x + 2 eta` at the model's 20 ms step. `modeling.md` has white input noise
only: $\sigma^{in}$ is per step and independent across steps.

### The workaround

The OU process is a model of its own, so it can be a subnetwork: a one-variable `Linear` with
$A = -1/\tau$, integrated with `euler_maruyama` at the same $\Delta$, with state noise, and
connected one-to-one (a sparse identity) into the target's input port. With $\tau = 2000$ ms,
$\Delta = 20$ ms and $\sigma = 2/\sqrt{20}$, the Euler–Maruyama update is exactly the wbs one.

### The problem

The workaround is exact and composes with everything else (delays, `parameters=`, monitors on
the noise), and the subnetwork framing is conceptually clean. But it is not user friendly:
coloured input noise, a common need, takes an extra model, subnetwork, connection and noise
setting, plus knowing that Euler–Maruyama of a linear model is the exact AR(1) update.

### Options

- **A. Keep the workaround,** and document it as the recipe, possibly with a helper that builds
  the OU subnetwork and its connection.
- **B. A coloured option on `set_input_noise`,** e.g. a correlation time. This changes
  `modeling.md` (the input noise model) and `usage_sketch.py`.
