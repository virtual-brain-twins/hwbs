#!/usr/bin/env bash
# Provisions the projects developed in this container: hwbs and tvb-root.
set -euo pipefail

MAIN=/workspaces/hwbs
PROJECTS=("$MAIN" /workspaces/tvb-root)

# Fresh named volumes mount as root-owned, and Docker creates any missing parent
# directory as root too -- so ~/.cache must be chowned or nothing else can cache there.
sudo chown vscode:vscode /home/vscode/.cache
sudo chown -R vscode:vscode /home/vscode/.cache/uv /home/vscode/.claude
for d in "${PROJECTS[@]}"; do
    if [ -d "$d/.venv" ]; then
        sudo chown vscode:vscode "$d/.venv"
    fi
done

(cd "$MAIN" && uv sync --extra cuda --group examples)
(cd /workspaces/tvb-root && uv sync)