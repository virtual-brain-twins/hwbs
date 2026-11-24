# hwbs — working notes for Claude

`hwbs` simulates whole-brain networks that are heterogeneous in model form (equations or
ANN-based), formalism (continuous- or discrete-time), numerical method, and time step.
JAX-first: one simulation is one traced, `jit`-compiled function.

## Documents and their authority

Read `modeling.md`, `usage_sketch.py` and `design.md` before touching code, and
`trained_model_format.md` before touching trained models. They are not peers:

| Document | Status |
| --- | --- |
| [docs/theory/modeling.md](docs/theory/modeling.md) | **Normative.** The mathematics, the notation, and the modeling choices. |
| [docs/usage_sketch.py](docs/usage_sketch.py) | **Normative.** The public API, as the user will write it. Not runnable. |
| [docs/reference/trained-model-format.md](docs/reference/trained-model-format.md) | **Normative.** The file format of trained models, owned by hwbs; producers such as ndsr export to it. |
| [docs/design.md](docs/design.md) | The technical design: architecture, package layout, algorithms, test plan. |

**Do not deviate from `modeling.md`, `usage_sketch.py` or `trained_model_format.md`, and do not
edit them, without asking the user first.** They are the settled output of a long design stage.
If the implementation seems to require a change to one of them — a signature that cannot work,
a semantics that is ambiguous or contradictory — stop and raise it; do not resolve it silently
in code, and do not quietly implement something adjacent to what the sketch shows. Flagging a real problem is
welcome; deciding it alone is not.

`design.md` is the reference for *how*, and is expected to grow detail during implementation.
It may be extended freely where it is silent, but a change that contradicts what it already
says is a design change: raise it. When the code and `design.md` disagree, one of them is a
bug — say which.

`modeling.md` §Notation is the authority on symbols; `design.md` §Vocabulary maps each symbol
to its name in code. Use those names. Do not invent a second word for something that already
has one.

## Environment

Devcontainer, `uv`, Python 3.12, JAX on CUDA.

- **Always `uv run ...`** — `uv run pytest`, `uv run python -c ...`. Never bare `python` or
  `pip`; there is no system Python on `PATH`.
- Dependencies via `uv add` / `uv add --dev`, never by hand-editing `pyproject.toml`.
- `uv.lock` is committed; keep it in sync.

## Architecture invariants

Three layers ([design.md §2](docs/design.md)), and nothing leaks backwards:

```
SPEC (mutable, validating)  ->  PLAN (frozen, static) + PARAMS (pytree)  ->  RUNTIME (pure)
```

- `Plan` is a **static** argument to the jitted function: hashable, no arrays. `Params` and
  `SimState` are **pytrees**, so `grad` and `vmap` work without recompiling.
- What belongs in `Plan` is *what `jit` must specialize on*, not what feels structural. Delays
  are dynamic and live in `Params`; the run length is static and lives in `Plan`.
- The plan is internal. Users touch spec objects and `simulate()`.
- Three places do work, and they are distinct: the **host** (plain Python/NumPy, exact
  `Fraction` arithmetic, `configure()` and pre-call checks), the **prologue** (inside `jit`,
  ahead of the loop, once per call), the **scan body** (once per superstep). Know which one
  you are writing.

## JAX rules

- Static shapes. No Python control flow over traced values. No mutation inside the loop.
- The scan body is straight-line code: the firing set at each tick is a compile-time constant,
  so there is no `lax.cond` on the schedule.
- Model functions are written **for a single node**; `vmap` over nodes is applied in
  `network/compile.py`. Keep model code readable and unbatched.
- Anything derived from a delay is computed in the prologue, never in the scan body.

## Conventions

- **Units**: time in ms, lengths in mm, velocities in mm/ms. Public API takes ms.
- **Array layout is `(time, nodes, features)`** ([design.md §1.6](docs/design.md)). Subsets keep
  the order and drop the rest. Connectivity is `(n_tgt, n_src)`, indexed `[to, from]`.
- **Time is an integer.** Everything in the loop is integer arithmetic on base ticks. `dt` is an
  exact `Fraction` on the host (`Fraction(str(dt))` for user floats). Delays are the one
  float exception. No float comparison ever decides which grid point something lands on.
- Ports, parameters and subnetworks are addressed **by name**; monitors are an ordered list
  addressed **by index**.
- Errors quote user-facing names, not internal indices. Typed errors live in `errors.py`.
- Validate eagerly where a single object suffices; everything cross-cutting at `configure()`.

## Style

- Type annotations everywhere, including internal helpers. Aliases in `typing.py`.
- Match the surrounding code. Comments explain *why*, not *what* — the design docs already say
  what.
- Prefer the module layout in [design.md §3](docs/design.md); it encodes an ownership split
  (which concern owns which decision), so putting code in the "wrong" module is a design leak,
  not a filing error.

## Testing

`uv run pytest` for a single run; `scripts/check.sh` for everything (ruff, pyright,
pytest) — that script is the local stand-in for CI until GitLab runners exist, and is what
a future `.gitlab-ci.yml` should call rather than restate. The strategy is
[design.md §6](docs/design.md) — read it before writing tests.

Two kinds of assertion, and do not blur them:

- **Bitwise equalities** that pin correctness: permuting the subnetwork list changes nothing;
  chained runs equal one long run, noise included; dynamic delays reproduce baked-in ones.
  Zero-delay coupling having no lag is the same kind of check, but holds to round-off only:
  splitting a subnetwork changes the summation order of the coupling.
- **Accuracy measurements** that must *not* be exact: convergence orders, the order loss from
  frozen inputs, noise statistics.

Analytic references (linear ODE vs. matrix exponential, OU statistics, reference DDE) are
infrastructure, not tests — they carry the suite.

x64 matters: at float32 the convergence tests measure the floor, not the method.

## Current state

**M0–M8 are implemented**: `timegrid`, model protocols, `Linear` and `WilsonCowan`,
Euler/Heun, `Result`, warm-up and `state=` continuation (M0); observable ring buffers,
intra-subnetwork connections with dynamic delays resolved in the prologue, `Coupling`/`Direct`,
the `(n_tgt, K)` gather at `K = n_src`, `set_post`, an explicit `history=`, and
`TemporalAverage`/`Raw`/`Subsample` (M1); `rk4`, state noise (`set_state_noise`),
`euler_maruyama`/`heun_stochastic`, per-subnetwork PRNG keys in `SimState` from
`simulate(key=)` (M2); several subnetworks, `Network.connect` (M3); the multi-rate schedule
(`network/schedule.py`, superstep up to `MAX_SUPERSTEP`), all five bridges -- `ceil`/`nearest`
with static delays and a configure-time causality check, `linear`, and `mean` through
windowed-mean buffers derived from the history (M4); discrete-time models with a
pass-through stepper (`integrate/discrete.py`) and a `stochastic` flag for a probabilistic `F`,
input noise (`set_input_noise`), and a first, provisional RSSM, warm-up being the way to its
latent init (M5); the `Bold` monitor, a
`TemporalAverage` with a Balloon–Windkessel stage carried in `MonitorState`, the `Difference`,
`Kuramoto` and `Sigmoidal` couplings, and `simulate(parameters=...)` -- overrides in user units by
subnetwork name and connection handle (`network/parameters.py`), tracer-safe, so `vmap`/`grad`/
`jit` reach the parameters through `simulate`, with `Result` a pytree (M6); sparse connectivity
-- a scipy sparse `weights=` canonicalized into edges (`connectivity/sparse.py`), the fan-in-major
`(n_tgt, K)` layout through the same gather as dense, `max_fan_in=` bounding `K` (in place of
the `max_nnz=` design.md first had), delays and the horizon read on the support, per-edge and
whole-pattern overrides through `parameters=`, and every connection reading a buffer derived
from the history, keyed by (`pi_src`, `n_w`) (M7); trained models read from
[trained-model-format.md](docs/reference/trained-model-format.md) files or built from typed parts
(`Column`, `Scaling`, `MLP`, `cells`) -- `DeterministicRNN` and `RSSM` on a shared `TrainedModel`
base, `hwbs.models.ann.load`, the reader validating every rule of its §6 -- and `DiscreteModel.step` taking the step's `n_eps` normals `eps` in place of a key, drawn in
blocks with the rest of the noise (M8). Their tests reproduce reference rollouts of files ndsr
exported (`tests/data/trained/`, written by `scripts/export_test_models.py` in ndsr's
environment).
What is not built is rejected explicitly (`NotImplementedError`) rather than absent silently: a
traced sparsity pattern (a `vmap` over connectomes).
All stages of [design.md §7](docs/design.md) are implemented.

wbs's `WholeBrainModel.ipynb` is reproduced as `local/examples/05_wbs_whole_brain_model.ipynb` (local only, not in git):
wbs's `scripts/convert_to_hwbs.py` writes its legacy model to the format, with `WBM.simulate`
runs to check against (round-off without noise; statistics with), and the OU input noise is an
auxiliary subnetwork ([design_issues.md](docs/design_issues.md) §4).
