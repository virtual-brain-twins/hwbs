#!/usr/bin/env bash
#
# Local stand-in for CI, until GitLab runners exist.
#
# When runners do arrive, .gitlab-ci.yml should *call* this script rather than restate it,
# so that local and CI checks cannot drift apart.
#
# Two variants are deliberately not run here, because today they would only pass trivially:
#
#   float32 smoke -- add from M0, once there is a simulator to exercise. This is what stock
#   JAX gives users; the suite otherwise only ever runs at x64, which no default user has.
#       HWBS_TEST_X64=0 uv run pytest -m "not x64"
#
#   CPU packaging check -- run before a release, or after a dependency change. Verifies the
#   base dependency set is sufficient without the `cuda` extra.
#       JAX_PLATFORMS=cpu uv run pytest
#
# Any argument is forwarded to pytest, e.g.  scripts/check.sh -k timegrid -x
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

step "pytest"
set +e
uv run pytest "$@"
rc=$?
set -e
# 5 is "no tests collected". Expected while the suite is empty; delete this branch once it
# is not, so that an empty collection goes back to being the failure it should be.
if [ "$rc" -eq 5 ]; then
    printf 'note: no tests collected -- the suite is still empty (pre-M0)\n'
elif [ "$rc" -ne 0 ]; then
    exit "$rc"
fi

printf '\n\033[1;32mall checks passed\033[0m\n'
