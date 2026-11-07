#!/usr/bin/env bash
# Run a command under the resource monitor.
# Usage: scripts/run_guarded.sh <log-prefix> -- <command...>
set -euo pipefail

if (($# < 3)) || [[ "$2" != "--" ]]; then
  echo "usage: $0 <log-prefix> -- <command...>" >&2
  exit 2
fi
PREFIX="$1"
shift 2
mkdir -p "$(dirname "$PREFIX")"

setsid "$@" &
PID=$!
python3 scripts/monitor.py --pid "$PID" --log "${PREFIX}.monitor.csv" &
MONITOR=$!
STATUS=0
wait "$PID" || STATUS=$?
kill "$MONITOR" 2>/dev/null || true
wait "$MONITOR" 2>/dev/null || true
exit "$STATUS"
