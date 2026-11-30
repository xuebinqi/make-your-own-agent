#!/usr/bin/env bash
# Start the agent web server as a background process.
#
# The process serves the chat UI over HTTP; interact with it by opening
# http://localhost:8080 in a browser. Customize the port with
# AGENT_HTTP_ADDR=:9090 ./scripts/start.sh
set -euo pipefail
cd "$(dirname "$0")/.."

BIN=agent
PID_FILE=agent.pid
LOG_FILE=agent.log
HTTP_ADDR=${AGENT_HTTP_ADDR:-:18080}

if [ -f "$PID_FILE" ] && kill -0 "$(cat "$PID_FILE")" 2>/dev/null; then
    echo "agent already running (pid $(cat "$PID_FILE"))"
    exit 0
fi

go build -o "$BIN" ./cmd/agent

nohup "./$BIN" -http "$HTTP_ADDR" >> "$LOG_FILE" 2>&1 &
echo $! > "$PID_FILE"

echo "agent web server started (pid $(cat "$PID_FILE"))"
echo "  UI:     http://localhost${HTTP_ADDR}"
echo "  log:    $LOG_FILE"
echo "  reload: ./scripts/reload.sh   stop: ./scripts/stop.sh"
