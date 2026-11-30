#!/usr/bin/env bash
# Shell used by every VS Code task (.vscode/tasks.json "options.shell"): activates the repo's
# .venv, then runs the task's command with bash. VS Code calls it as: nc-venv-shell.sh -c "<command>"
root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

if [[ ! -x "$root/.venv/bin/python" ]]; then
    echo "No Python environment in $root/.venv." >&2
    echo "Run the VS Code task \"Environment Setup/Update\" first (or: bash scripts/nc-setup-env.sh)." >&2
    exit 1
fi

# shellcheck disable=SC1091
source "$root/.venv/bin/activate"
exec /bin/bash "$@"
