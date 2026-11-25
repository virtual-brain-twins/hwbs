# Migration of the design-stage documents (temporary)

Deleted in step 7, together with `design.md`, `design_issues.md` and `usage_sketch.py`, once
every row is **done**. Not part of the site.

Destinations: **doc** = a public docstring (the API reference); **mod** = a module docstring;
**concepts** / **developer** = those pages; **dropped** = with the reason given.

## design.md

| Section | Destination | Status |
| --- | --- | --- |
| §1 principles 1–2 (JAX-first, three layers) | developer: Architecture, JAX rules | done |
| §1.3 a model is a description | mod `models/base.py` | done (already there) |
| §1.4 one connection concept | concepts: Connections (`Subnetwork.connect` is `Network.connect` at both ends, doc) | done |
| §1.5 named structure, indexed sequences | concepts: Model, subnetwork, network | done |
| §1.6 array layout | concepts: Monitors; developer: JAX rules; doc `connect` (`[to, from]`) | done |
| §1 out of scope for v1 | concepts: Limitations | done |
| Vocabulary | concepts: From the theory to the code | done |
| §2 diagram, host/prologue/scan body | developer: Architecture | done |
| §2 Plan static, Params pytree, what sorts into Plan | developer: Architecture; mod `network/plan.py` | done |
| §2 delays dynamic, sparsity dynamic | developer: Architecture; mod `runtime/prologue.py`, `connectivity/sparse.py` | done |
| §2 the plan is internal; `parameters=` | doc `Network.simulate`; mod `network/parameters.py` | done |
| §2 `configure` two stages, cached on `(T, warmup)` | doc `Network.configure`, `Network.simulate`; developer | done |
| §2 connections accumulated on the subnetwork | doc `Subnetwork.connect`, `Network.connect` | done |
| §2 eager validation; "checked at configure()" list | developer: Architecture (the rule) | done; the list dropped: the checks are the code, and their errors say what failed |
| §3 package layout, ownership table | developer: Package layout | done |
| §4.1 model protocols, `Theta`, `ParamSpec` | doc `ContinuousModel`, `DiscreteModel`, `ParamSpec` | done |
| §4.1 `eps` rather than a key | mod `models/base.py` (`DiscreteModel` comment) | done |
| §4.1 pass-through stepper | mod `integrate/discrete.py` | done (already there) |
| §4.1 trained models: parts, checks, `from_file`, `load` | mod `models/ann/__init__.py`, `format.py`, `layers.py`; doc `RSSM`, `DeterministicRNN` | done (already there) |
| §4.2 subnetwork, method/dt | doc `Subnetwork` | done |
| §4.2 input ports: sum, h_post, then input noise; identity on unconnected ports | mod `ports.py`; doc `set_post`, `set_input_noise` | done (the identity rule is a configure error, self-explaining) |
| §4.3 Connection parameters | doc `Subnetwork.connect` | done |
| §4.3 π as coefficient vectors; `reduce_ports` spelling | mod `connectivity/select.py`; doc `connect` | done |
| §4.3 Coupling protocol, shipped couplings | doc `Coupling` and each coupling | done |
| §4.3 `ref_port` single port in v1 | doc `connect` | done |
| §4.4 time is an integer | concepts: Time; developer: JAX rules | done |
| §4.4 delay as float, snapping | mod `connectivity/delays.py` | done (already there) |
| §4.4 history buffer, absolute addressing | mod `connectivity/history.py` | done (already there) |
| §4.4 horizon formula, support | mod `connectivity/history.py` | done |
| §4.4 the gather, `q`, phases, offsets in the prologue | mod `connectivity/bridge.py`, `runtime/prologue.py` | done (already there) |
| §4.4 delays dynamic; `max_delay`; ceil/nearest static | doc `connect`; developer: Architecture | done |
| §4.4 gradients only through linear | doc `connect` (`bridge`); concepts: Bridges | done |
| §4.4 bridge table, derived mean buffers | concepts: Bridges; mod `connectivity/history.py` | done |
| §4.4 only linear may read ahead; causality check | mod `connectivity/bridge.py` (`is_causal`); doc `connect` | done |
| §4.4 linear at a grid point | mod `connectivity/bridge.py` | done (already there) |
| §4.4 gather, not a matrix product | mod `connectivity/history.py` | done |
| §4.5 state noise in the stepper; schemes | mod `noise.py`, `integrate/base.py`, `integrate/stochastic.py` | done (already there) |
| §4.5 state-variable addressing; rk4 rejected | doc `set_state_noise`; developer: nothing chosen silently | done |
| §4.5 keys: consumers, `step_key`, name-sorted split | mod `noise.py` (and its functions) | done |
| §4.5 noise blocks, `noise_block` | mod `runtime/loop.py`, `noise.block_size` | done (already there) |
| §4.5 `key=` on simulate | doc `Network.simulate` | done |
| §4.5 one increment per step | mod `integrate/stochastic.py` (`heun_stochastic`) | done (already there) |
| §4.6 monitor pipeline, `reduce_ports` | mod `monitors/base.py`; doc monitors | done |
| §4.6 Bold equations, constants, rest, substeps | mod `monitors/bold.py`; doc `Bold` | done (already there) |
| §4.6 dt / window / align, labels | doc `TemporalAverage`; mod `monitors/temporal.py` | done |
| §4.6 ring vs accumulator | doc `monitors/temporal.feed` | done (already there) |
| §4.6 Raw/Subsample/TemporalAverage as kinds | mod `monitors/temporal.py` | done |
| §4.6 outputs preallocated, written on completion | mod `runtime/loop.py` | done |
| §4.7 SimState contents | mod `runtime/state.py` | done (`SimState` docstring) |
| §4.7 init forms, history, warm-up, final_state | doc `Network.simulate`; concepts: Running | done |
| §4.7 warm-up and record separately jitted | mod `runtime/loop.py` | done |
| §4.7 Result indexing | doc `Result`, `Series` | done |
| §4.8 motivation and vocabulary (edge, nnz, K) | mod `connectivity/sparse.py` | done |
| §4.8 fan-in-major layout, no scatter, one kernel | mod `connectivity/sparse.py` | done |
| §4.8 padding, hubs, hybrid not built | mod `connectivity/sparse.py` | done |
| §4.8 K a shape, pattern dynamic, `max_fan_in` | mod `connectivity/sparse.py`; doc `connect`; developer | done |
| §4.8 overrides edge by edge | doc `Network.simulate`; mod `network/parameters.py` | done |
| §4.8 support includes stored zeros; canonicalization | mod `connectivity/sparse.py`; doc `connect` | done |
| §4.8 lengths read on the support | doc `connect`; `sparse.on_support` | done |
| §4.8 nothing switches silently | mod `connectivity/sparse.py`; developer | done |
| §4.8 reducing the buffer ahead of the gather | mod `connectivity/history.py` | done |
| §4.8 forecloses grad off the support; no delay bucketing | mod `connectivity/sparse.py` | done |
| §5 time grid, Fraction | mod `timegrid.py`; concepts: Time | done (already there) |
| §5 smallest dt, not gcd; superstep; MAX_SUPERSTEP | mod `network/schedule.py`; developer: The loop | done |
| §5 dtype, x64 | developer: Tests | done |
| §5 prologue | mod `runtime/prologue.py` | done (already there) |
| §5 one subnetwork step | developer: The loop | done |
| §5 ordering | developer: The loop | done |
| §5 inputs frozen across stages | concepts: Limitations; mod `integrate/base.py` | done |
| §5 known limitation: slow reads fast | concepts: Limitations | done |
| §6 testing strategy | developer: Tests (the two kinds, references, x64) | done; the per-area list dropped: each test module and test names what it pins |
| §7 implementation stages | dropped: in the git history; CHANGELOG for the release | done |

## design_issues.md

| Section | Destination | Status |
| --- | --- | --- |
| #1 `set_state_noise` addressing (resolved) | mod `noise.py` (why the two noises are separate); doc `set_state_noise` | done |
| #2 compile without running (open) | GitLab issue, draft `local/issues/01-compile-without-running.md` | to file |
| #3 noise part (resolved) | mod `noise.py`, `runtime/loop.py` | done |
| #3 coupling gather cost (open) | GitLab issue, draft `local/issues/02-coupling-gather-cost.md` | to file |
| #4 coloured input noise (open) | GitLab issue, draft `local/issues/03-coloured-input-noise.md` | to file |

## usage_sketch.py

| Comment block | Destination | Status |
| --- | --- | --- |
| Header: units | concepts: Time | done |
| RSSM: `dt` intrinsic, read-only | doc `DiscreteModel`, `RSSM` | done |
| Input and output ports explained | concepts: Ports and observables | done |
| Parameters by name, broadcast | doc `Subnetwork` | done |
| `connect`, `w[to, from]` | doc `connect`; concepts | done |
| Sparse weights, stored zeros, dense lengths | doc `connect` | done |
| Multiple sources, `reduce_ports` | doc `connect` | done |
| Couplings, `needs_target`, `ref_port` | doc `connect`, `Coupling` | done |
| Delays with lengths/velocity; `min_velocity` | doc `connect`; concepts | done |
| `set_post` | doc `set_post` | done |
| Input noise | doc `set_input_noise`; concepts: Noise | done |
| State noise on a discrete model | doc `set_state_noise` | done |
| Monitors: ports, reduce_ports, dt/window/align, index | doc monitors, `set_monitors`; concepts | done |
| Continuous subnetwork: method, dt; multiples of the smallest | doc `Subnetwork`; concepts: Time | done |
| State noise units | doc `set_state_noise`; concepts: Noise | done |
| Network, `net.connect`, bridges | doc `Network.connect`, `connect` (`bridge`); concepts: Bridges | done |
| `subnet.connect` is sugar for `net.connect` | doc `Network.connect` | done |
| `configure()` | doc `Network.configure` | done |
| Initial conditions, history, warm-up for latent states | doc `Network.simulate` | done |
| Logic of the simulation | developer: The loop | done |
| `simulate`, warm-up keeps monitors, align labels | doc `Network.simulate`, `TemporalAverage` | done |
| Results indexing | doc `Result`; concepts: Running | done |
| `final_state` continuation | doc `Network.simulate`; concepts; tutorial 2 (step 5) | done |
| The whole sketch, as a runnable walk-through | tutorials 01–04 | done; what they leave out (`set_post`, input noise, sparse weights, `reduce_ports`, other couplings) is in the reference |

## References left in the code

About 75 references to `design.md §…`, `usage_sketch.py` and `design_issues.md` in `src/`,
`tests/` and `pyproject.toml`, rewritten or removed in step 7.
