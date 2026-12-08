#!/usr/bin/env bash
# Start the museum setup without VS Code (macOS): same as the VS Code task
# "headset + viewer + monitor". Runs nc-cleanup.sh first, then opens one Terminal
# window per part (engine, monitor, viewer), as VS Code opens one panel per task.
# Used by "Start Neurocinema.command"; stop with "Stop Neurocinema.command".
set -u
root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$root"

if [[ ! -x "$root/.venv/bin/python" ]]; then
    echo "No Python environment in $root/.venv." >&2
    echo "Set it up once with: bash scripts/nc-setup-env.sh" >&2
    exit 1
fi

bash scripts/nc-cleanup.sh
echo

# Terminal runs a file it is given but passes it no arguments, so each part gets a
# small launcher in run/ (git-ignored), rewritten on every start.
mkdir -p run
start_part() {  # start_part <name> <command>
    local name="$1" cmd="$2" file="$root/run/start-$1.command"
    cat >"$file" <<EOF
#!/usr/bin/env bash
printf '\\033]0;Neurocinema: $name\\007'
cd "$root"
source .venv/bin/activate
echo "\$ $cmd"
exec $cmd
EOF
    chmod +x "$file"
    echo "starting: $name"
    open -a Terminal "$file"
}

start_part engine  "nc-engine"
start_part monitor "nc-monitor --port 7002"
start_part viewer  "python viewer/nc_viewer.py --osc-port 7003"

echo
echo "Neurocinema is starting in three Terminal windows (engine, monitor, viewer)."
echo "Status page: http://127.0.0.1:8081   Viewer: http://127.0.0.1:8080"
echo "To stop: double-click \"Stop Neurocinema.command\"."
