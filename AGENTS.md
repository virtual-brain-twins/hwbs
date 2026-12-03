# hwbs — notes for coding agents

`hwbs` simulates whole-brain networks that are heterogeneous in model form (equations or
ANN-based), formalism (continuous- or discrete-time), numerical method, and time step.
JAX-first: one simulation is one traced, `jit`-compiled function.

## What is settled, and where things are written

**Ask the user before changing any of these, and do not resolve a conflict with them silently
in code:**

- [docs/theory/modeling.md](docs/theory/modeling.md): the mathematics, the notation and the
  modeling choices. Its §Notation is the authority on symbols.
- [docs/reference/trained-model-format.md](docs/reference/trained-model-format.md): the file
  format of trained models, owned by hwbs; producers such as ndsr export to it.
- The public API: the names exported from `hwbs`, `hwbs.models`, `hwbs.monitors`,
  `hwbs.coupling` and `hwbs.stimuli`, and their signatures and semantics.

If the implementation seems to need a change to one of them (a signature that cannot work, a
semantics that is ambiguous or contradictory), stop and raise it. Flagging a real problem is
welcome; deciding it alone is not.

Documentation lives as close to the code as possible, so that it changes with it:

- how to use an argument: its docstring (Google style), which the API reference is built from;
- how an algorithm works: the docstring of the module that implements it;
- what spans modules: [docs/developer.md](docs/developer.md) (architecture, package layout,
  the loop, tests) and [docs/concepts.md](docs/concepts.md) (the user's view, and the table
  from each symbol to its name in code).

Read `developer.md` before touching code. Use the names of the symbol table; do not invent a
second word for something that already has one.

## Environment

`uv`, Python 3.12, JAX (CUDA through the `cuda` extra).

- **Always `uv run ...`** — `uv run pytest`, `uv run python -c ...`. Never bare `python` or
  `pip`.
- Dependencies via `uv add` / `uv remove` (`--group docs`, `--group validation`), never by
  hand-editing `pyproject.toml`. `uv.lock` is committed; keep it in sync.
- `uv sync --group X` is exact and drops what is not named; to restore everything, run
  `uv sync --extra cuda --all-groups`.

## Architecture invariants

Three layers, and nothing leaks backwards:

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
- The package layout encodes which concern owns which decision (`developer.md`, Package
  layout), so code in the "wrong" module is a design leak, not a filing error.

## JAX rules

- Static shapes. No Python control flow over traced values. No mutation inside the loop.
- The scan body is straight-line code: the firing set at each tick is a compile-time constant,
  so there is no `lax.cond` on the schedule.
- Model functions are written **for a single node**; `vmap` over nodes is applied in
  `network/compile.py`. Keep model code readable and unbatched.
- Anything derived from a delay is computed in the prologue, never in the scan body.

## Conventions

- **Units**: time in ms, lengths in mm, velocities in mm/ms. Public API takes ms.
- **Array layout is `(time, nodes, features)`**. Subsets keep the order and drop the rest.
  Connectivity is `(n_tgt, n_src)`, indexed `[to, from]`.
- **Time is an integer.** Everything in the loop is integer arithmetic on base ticks. `dt` is an
  exact `Fraction` on the host (`Fraction(str(dt))` for user floats). Delays are the one
  float exception. No float comparison ever decides which grid point something lands on.
- Ports, parameters and subnetworks are addressed **by name**, and so are connections and
  stimuli given `name=`: one namespace, that of `simulate(parameters=...)`. Monitors are an
  ordered list addressed **by index**.
- Errors quote user-facing names, not internal indices. Typed errors live in `errors.py`.
- Validate eagerly where a single object suffices; everything cross-cutting at `configure()`.
- What is not built is rejected explicitly (`NotImplementedError`), never silently absent.

## Style

- Type annotations everywhere, including internal helpers. Aliases in `typing.py`.
- Match the surrounding code. Comments explain *why*, not *what*.
- Docstrings short: what a user relies on, right where the argument is.

## Testing

`uv run pytest` for a single run; `scripts/check.sh` for everything (ruff, pyright, pytest at
x64 and float32, the strict docs build with the tutorials executed). CI should call that script
rather than restate it.

Two kinds of assertion, and do not blur them:

- **Bitwise equalities** that pin correctness: permuting the subnetwork list changes nothing;
  chained runs equal one long run, noise included; dynamic delays reproduce baked-in ones.
  Zero-delay coupling having no lag is the same kind of check, but holds to round-off only:
  splitting a subnetwork changes the summation order of the coupling.
- **Accuracy measurements** that must *not* be exact: convergence orders, the order loss from
  frozen inputs, noise statistics.

Analytic references (`tests/reference.py`: linear ODE vs. matrix exponential, OU statistics,
reference DDE) are infrastructure, not tests — they carry the suite. x64 matters: at float32 the
convergence tests measure the floor, not the method.

The validation notebooks (`docs/validation/`) are not run by `check.sh`; re-run them by hand
after a change that could move their numbers.
