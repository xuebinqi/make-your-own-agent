#!/usr/bin/env bash
# Stop the background agent gracefully (SIGTERM, then SIGKILL if needed).
set -euo pipefail
cd "$(dirname "$0")/.."

PID_FILE=agent.pid

if [ ! -f "$PID_FILE" ]; then
    echo "agent is not running (no $PID_FILE)"
    exit 0
fi

PID=$(cat "$PID_FILE")
if ! kill -0 "$PID" 2>/dev/null; then
    echo "agent is not running (stale $PID_FILE)"
    rm -f "$PID_FILE"
    exit 0
fi

kill "$PID" # SIGTERM: the agent prints Goodbye! and exits

# Wait up to 5s for a clean exit before force-killing.
for _ in $(seq 1 50); do
    kill -0 "$PID" 2>/dev/null || break
    sleep 0.1
done
if kill -0 "$PID" 2>/dev/null; then
    echo "agent did not exit in time, force killing"
    kill -9 "$PID"
fi

rm -f "$PID_FILE"
echo "agent stopped"
