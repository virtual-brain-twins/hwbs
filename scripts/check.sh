#!/usr/bin/env bash
#
# Local stand-in for CI, until GitLab runners exist.
#
# When runners do arrive, .gitlab-ci.yml should *call* this script rather than restate it,
# so that local and CI checks cannot drift apart.
#
# pytest runs twice: at x64, and as the float32 smoke job -- float32 is what stock JAX gives
# users, and the suite would otherwise only ever run at a precision no default user has.
#
# One variant is deliberately not run here:
#
#   CPU packaging check -- run before a release, or after a dependency change. Verifies the
#   base dependency set is sufficient without the `cuda` extra.
#       JAX_PLATFORMS=cpu uv run pytest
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

step "pytest (x64)"
uv run pytest "$@"

step "pytest (float32 smoke)"
HWBS_TEST_X64=0 uv run pytest -m "not x64" "$@"

step "docs (mkdocs build --strict)"
NO_MKDOCS_2_WARNING=1 uv run --group docs mkdocs build --strict --quiet

printf '\n\033[1;32mall checks passed\033[0m\n'
