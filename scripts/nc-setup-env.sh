#!/usr/bin/env bash
# Create or update the repo's Python environment in .venv (VS Code task "Environment Setup/Update").
# Safe to run again at any time: it reuses .venv and only installs what changed.
#
#   bash scripts/nc-setup-env.sh            # create / update
#   bash scripts/nc-setup-env.sh --fresh    # delete .venv and rebuild it from scratch
#
# Installs the package in editable mode with the muse + dev extras (nc-engine, nc-monitor,
# nc-osc-*, muselsl, pytest) and the camera bench requirements (mediapipe, opencv).
set -euo pipefail

root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
venv="$root/.venv"
cd "$root"

# Never pick up the venv's own python when looking for a base interpreter.
PATH="$(printf '%s' "$PATH" | tr ':' '\n' | grep -vxF "$venv/bin" | paste -sd: -)"
unset VIRTUAL_ENV PYTHONHOME

ok_version() {  # python >= 3.11
    "$1" -c 'import sys; sys.exit(0 if sys.version_info >= (3, 11) else 1)' 2>/dev/null
}

if [[ "${1:-}" == "--fresh" && -d "$venv" ]]; then
    echo "==> Removing $venv"
    rm -rf "$venv"
fi

# An existing .venv is kept unless its interpreter is gone (e.g. Python upgraded) or too old.
if [[ -d "$venv" ]] && ! ok_version "$venv/bin/python"; then
    echo "==> $venv is broken or older than Python 3.11: rebuilding it"
    rm -rf "$venv"
fi

if [[ ! -d "$venv" ]]; then
    base=""
    # 3.12 first: vqf ships macOS arm64 wheels for it (others build C++ from source).
    for cand in python3.12 python3.13 python3.11 python3; do
        if command -v "$cand" >/dev/null && ok_version "$cand"; then base="$(command -v "$cand")"; break; fi
    done
    if [[ -z "$base" ]]; then
        echo "ERROR: no Python 3.11+ found. Install one (macOS: brew install python@3.12) and run this again." >&2
        exit 1
    fi
    echo "==> Creating $venv with $base ($("$base" --version))"
    "$base" -m venv "$venv"
fi

py="$venv/bin/python"
echo "==> Using $("$py" --version) at $py"
"$py" -m pip install --upgrade --quiet pip
echo "==> Installing neurocinema[muse,dev] (editable) + camera bench requirements"
"$py" -m pip install -e ".[muse,dev]" -r bench/camera/requirements.txt

echo "==> Checking imports"
"$py" - <<'EOF'
import importlib, sys
missing = []
for mod in ("neurocinema", "numpy", "pythonosc", "vqf", "muselsl", "pylsl", "pytest", "cv2", "mediapipe"):
    try:
        importlib.import_module(mod)
    except Exception as e:  # muselsl imports pylsl, which raises RuntimeError when liblsl is missing
        missing.append(f"  {mod}: {e}")
if missing:
    print("Some modules failed to import:\n" + "\n".join(missing))
    print("If pylsl cannot find liblsl (macOS): brew install labstreaminglayer/tap/lsl")
    sys.exit(1)
print("All modules import.")
EOF

echo
echo "Environment ready: $venv"
echo "Every VS Code task runs inside it. In a terminal: source .venv/bin/activate"
