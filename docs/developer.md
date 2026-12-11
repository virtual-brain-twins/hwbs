# Developer guide

## Setup

The repository has a devcontainer (`.devcontainer/`, with a GPU variant in `gpu/`). Outside it,
install [uv](https://docs.astral.sh/uv/) and run:

```bash
uv sync                      # add --extra cuda for a GPU
scripts/check.sh             # ruff, pyright, pytest at float64 and float32, docs build
uv run --group docs mkdocs serve
```

Always go through `uv run`. Dependencies change through `uv add` and `uv remove` only, and
`uv.lock` is committed.

## Architecture

```
SPEC      Model, Subnetwork, Network, monitors          mutable, validating
  │ configure(T, warmup): resolve names, build the schedule, size buffers
  ▼
PLAN      Plan   - static: shapes, buffer lengths, run length, schedule, callables
          Params - dynamic pytree: weights, delays, parameters, noise amplitudes, stimuli
  │ jit
  ▼
RUNTIME   prologue (once per call) -> lax.scan over supersteps            pure
```

- **Work happens in three places.** Know which one you are writing for:
    - the **host**: plain Python and NumPy, with exact `Fraction` arithmetic. This covers
      `configure()` and the checks run before each call.
    - the **prologue**: inside `jit`, ahead of the loop, run once per call.
    - the **scan body**: run once per superstep.
- **What goes in `Plan` is what `jit` must specialize on.** `Plan` is a static argument:
  hashable, with no arrays. `Params` and the simulation state are pytrees, so `grad` and
  `vmap` reach them without recompiling.
    - Delays look structural but are dynamic. Everything derived from a delay is computed in
      the prologue. `configure()` fixes only the history horizon, a shape, so its bound is
      declared (`max_delay=`) rather than discovered.
    - A sparsity pattern is dynamic too, while its fan-in width `K` is a shape
      (`max_fan_in=`).
    - The run length is static, since a scan length always is. The completed plan is
      therefore cached on `(T, warmup)`.
    - The exception is `ceil` and `nearest` bridges. Their causality check needs concrete
      delays, so they keep their delays in `Plan`.
- **The plan is internal.** Users touch the spec objects and `simulate()`, and
  `simulate(parameters=...)` is the supported route to new `Params`.
- **Validation.** Anything one object can check is checked eagerly, when it is built or
  configured. Anything that needs the whole network is checked at `configure()`. Errors quote
  user-facing names, never internal indices, and their types live in `errors.py`.
- **Nothing is chosen silently.** A bridge between rates must be given. Dense and sparse
  connections each take their own path, and no density threshold switches between them. A
  noisy subnetwork paired with `rk4` is rejected, not promoted to a stochastic method.

## Package layout

Each concern has one owner. Code placed in the wrong module leaks a decision across that
boundary.

| Concern | Owner |
| --- | --- |
| $f$, $F$, $g$, port and parameter names | `models/` (`library/`; `ann/` for trained models) |
| turning $f$ into a step of size $\Delta$ | `integrate/` |
| who talks to whom, how far, how strongly | `connectivity/` |
| what a connection does to the value it carries ($h^c_{pre}$) | `coupling.py` |
| what a port does with what arrives ($h_{post}$, input noise) | `ports.py`, `noise.py` |
| what drives a port from outside the network ($s$) | `stimuli/` |
| node count, per-node $\theta$, method, local clock | `network/subnetwork.py` |
| rates, schedule, validation, spec → plan | `network/schedule.py`, `network/compile.py` |
| `simulate(parameters=...)` → `Params` | `network/parameters.py` |
| executing the loop | `runtime/` (`prologue.py`, `kernel.py`, `loop.py`, `state.py`) |
| what is recorded, and at what rate | `monitors/` |
| exact time arithmetic | `timegrid.py` |

Algorithm notes live in the docstring of the module that implements them. Examples are the
ring buffers in `connectivity/history.py`, the bridges in `connectivity/bridge.py`, the sparse
layout in `connectivity/sparse.py` and the noise blocks in `runtime/loop.py`.

## The loop

- **Superstep.** The scan body covers `lcm` of all steps, measured in base ticks. Which
  subnetwork fires on which tick is a compile-time constant, so the body is straight-line code
  with no `lax.cond`. A superstep longer than `MAX_SUPERSTEP` is rejected (`schedule.py`).
- **One subnetwork step** (`runtime/kernel.py`) runs in this order:
    1. gather the delayed source observables of each connection, with the bridge applied;
    2. apply the coupling and the weights, sum per input port, and add the stimuli;
    3. apply `h_post`, then add the input noise;
    4. take the step, with the state noise added inside the stepper;
    5. observe, and write the observables into the history;
    6. feed the monitors.
- **Order independence.** Every subnetwork that fires on a tick reads the incoming state, and
  PRNG keys are assigned in name-sorted order. Permuting the subnetwork list therefore changes
  nothing, bitwise.
- **Noise** of step `j` is drawn from `fold_in(key, j)`, counted on the subnetwork's own grid.
  It is drawn in blocks of supersteps. Neither the block size nor where a run is split changes
  any result.

## JAX rules

- Static shapes. No Python control flow over traced values, and no mutation inside the loop.
- Model functions are written for **one node**. `vmap` over nodes is applied in
  `network/compile.py`.
- Time inside the loop is integer base ticks. Delays are the one float, converted on the host
  or in the prologue.
- Two tick counts are carried: `SimState.n` since the initial condition, which numbers the noise,
  and the simulation clock `n - origin`, which is 0 at the end of the warm-up and is what
  stimuli and time labels read. Both continue across chained runs.

## Tests

`scripts/check.sh` runs everything, and CI calls it rather than restating it (see
[Continuous integration](#continuous-integration)).

Write two kinds of assertion, and keep them apart:

- **Bitwise equalities pin correctness.** Examples: permuting subnetworks changes nothing;
  chained runs equal one long run, noise included; delays given through `parameters=` equal
  delays declared in the spec. Bitwise holds only where both sides run the same compiled code.
  Where they don't, compare to round-off with the `rtol` fixture: XLA on CPU fuses a multiply
  and an add into one FMA in one program and not in another. Examples: a sparse connection at
  full density against the dense path, noise drawn in blocks of different sizes, a `vmap`
  against a loop.
- **Accuracy measurements must not be exact.** Examples: convergence orders, the order lost to
  frozen inputs, noise statistics, dense against sparse on a genuinely sparse pattern.

The analytic references in `tests/reference.py` carry the suite: a linear ODE against the
matrix exponential, OU statistics, and a reference DDE. Run the convergence tests at x64,
because at float32 they measure the rounding floor rather than the method. The float32 pass of
`check.sh` deselects tests marked `x64`.

The trained-model tests reproduce the float64 reference rollouts of files written by a producer
of the format (`tests/data/trained/`): one file per cell and observation function, with random
weights. The files are committed, so the tests need nothing else. They were exported by ndsr, a
training package not yet public, and `scripts/export_test_models.py` regenerates them in its
environment.

## Documentation

Documentation lives as close to the code as possible:

- how to use an argument goes in its docstring (Google style, under `Args:`);
- how an algorithm works goes in its module's docstring;
- these pages hold only what spans modules.

The API reference is generated from the docstrings. A library model's state variables, ports
and parameter table are added to its docstring at build time, from the class itself
(`scripts/docs_model_tables.py`). `overrides/` holds the one theme override, the download
button of a notebook page. The tutorials in `docs/tutorials/` are stored without outputs and
executed on every build. `mkdocs build --strict` runs in `check.sh`, so a broken link, an
undocumented argument or a failing tutorial fails it.

The validation notebooks in `docs/validation/` need TVB, so they are stored with their
outputs and re-run by hand (the command is on their [index page](validation/index.md)) after a
change that could move their numbers.

The [theory](theory.md) and the [trained-model format](reference/trained-model-format.md)
are normative. A change to either, or to the public API, is a design decision. Propose it in an
issue first.

## Continuous integration

`.github/workflows/ci.yml` runs `scripts/check.sh` on every pull request and on every push to
`main`; it can also be started by hand on any branch, from the repository's Actions tab. It runs
with `UV_LOCKED=1`, so a `uv.lock` out of step with `pyproject.toml` fails the run instead of
being re-resolved. It runs on CPU and without the `cuda` extra, so it also checks that the base
dependencies suffice.

The documentation site is published from `main`, unversioned: it always shows `main`. The site
that `check.sh` builds is the one deployed to GitHub Pages, in a second job that runs only when
every check has passed.

## Releasing

Versions are `MAJOR.MINOR.PATCH`, set in `pyproject.toml` only; `hwbs.__version__` reads it
from the installed package. Before 1.0, a minor release may break the API, and the changelog
says so; a patch release only fixes.

1. Update `CHANGELOG.md`, and the version with `uv version --bump minor` (or `patch`).
2. Run `scripts/check.sh`.
3. Merge to `main`, and wait for CI to pass.
4. Tag `vX.Y.Z` on that commit, and push the tag.
5. Create a GitHub release from the `CHANGELOG.md` entry.
