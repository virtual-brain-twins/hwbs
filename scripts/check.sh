#!/usr/bin/env bash
#
# Every check, run locally and by CI (.github/workflows/ci.yml), which calls this script rather
# than restating it, so that local and CI checks cannot drift apart.
#
# pytest runs twice: at x64, and as the float32 smoke job -- float32 is what stock JAX gives
# users, and the suite would otherwise only ever run at a precision no default user has.
# The x64 run is on CPU, as CI runs it; the float32 run is on the default device, a GPU where
# there is one, as most users run. CPU and GPU compile differently (XLA on CPU fuses multiplies
# and adds into FMAs), so a check that passes on one may fail on the other.
#
# Any argument is forwarded to both pytest runs, e.g.  scripts/check.sh -k timegrid -x
#
set -euo pipefail
cd "$(dirname "$0")/.."

step() { printf '\n\033[1m== %s ==\033[0m\n' "$1"; }

step "ruff check"
uv run ruff check .

step "ruff format"
uv run ruff format --check .

step "pyright"
uv run pyright

step "pytest (x64, CPU)"
JAX_PLATFORMS=cpu uv run pytest "$@"

step "pytest (float32 smoke, default device)"
HWBS_TEST_X64=0 uv run pytest -m "not x64" "$@"

step "docs (mkdocs build --strict)"
NO_MKDOCS_2_WARNING=1 uv run --group docs mkdocs build --strict --quiet

printf '\n\033[1;32mall checks passed\033[0m\n'
