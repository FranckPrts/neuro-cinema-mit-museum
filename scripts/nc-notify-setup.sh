#!/usr/bin/env bash
# Turn on staff alerts (ntfy) on this machine: adds a [notify] section to config/local.toml.
# Leaves an existing [notify] section alone (edit it by hand). Restart the engine afterwards.
#
#   bash scripts/nc-notify-setup.sh                                  # new random test topic on ntfy.sh
#   bash scripts/nc-notify-setup.sh --topic nc-test-XXXX             # the same topic as another machine
#   bash scripts/nc-notify-setup.sh --title "NeuroCinema Mac"        # tell machines apart on a shared topic
#   bash scripts/nc-notify-setup.sh --server http://localhost:2586   # a self-hosted ntfy
set -euo pipefail
cd "$(dirname "$0")/.."

server="https://ntfy.sh"
topic=""
title="NeuroCinema"
while [ $# -gt 0 ]; do
  case "$1" in
    --server) server="$2"; shift 2 ;;
    --topic) topic="$2"; shift 2 ;;
    --title) title="$2"; shift 2 ;;
    *) echo "unknown argument: $1 (expected --server, --topic, --title)" >&2; exit 2 ;;
  esac
done

local_toml="config/local.toml"
if [ -f "$local_toml" ] && grep -qE '^[[:space:]]*\[notify\]' "$local_toml"; then
  echo "$local_toml already has a [notify] section; nothing changed:"
  sed -n '/^[[:space:]]*\[notify\]/,/^[[:space:]]*\[/p' "$local_toml" | sed '$ { /^[[:space:]]*\[/d; }'
  exit 0
fi

if [ -z "$topic" ]; then
  # 12 random bytes, URL-safe base64 (as Python's secrets.token_urlsafe(12))
  topic="nc-test-$(head -c 12 /dev/urandom | base64 | tr '+/' '-_' | tr -d '=\n')"
fi
if ! [[ "$topic" =~ ^[A-Za-z0-9_-]{1,64}$ ]]; then
  echo "topic must be 1 to 64 letters, digits, '-' or '_': $topic" >&2; exit 2
fi
case "$server" in http://*|https://*) ;; *) echo "server must start with http:// or https://" >&2; exit 2 ;; esac
server="${server%/}"

{
  [ -s "$local_toml" ] && echo
  echo "# Staff alerts (ntfy). Subscribe in the ntfy app or at $server/$topic"
  echo "[notify]"
  echo "enabled = true"
  echo "server = \"$server\""
  echo "topic = \"$topic\""
  echo "title = \"${title//\"/}\""
} >> "$local_toml"

echo "Added [notify] to $local_toml"
echo "  topic: $topic"
echo "Next:"
echo "  1. Subscribe: ntfy app (+, topic $topic) or $server/$topic in a browser"
echo "  2. Restart the engine: your phone gets \"Engine started\""
echo "  3. Status page (http://127.0.0.1:8081), Staff alerts (ntfy), Send"
