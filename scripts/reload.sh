#!/usr/bin/env bash
# Reload config.json without restarting the agent.
#
# Sends SIGHUP; the agent re-reads the config file it was started with
# (-config flag) and applies model, max_tokens, system, stream, log_level,
# base_url and api_key on the next turn.
set -euo pipefail
cd "$(dirname "$0")/.."

PID_FILE=agent.pid

if [ ! -f "$PID_FILE" ] || ! kill -0 "$(cat "$PID_FILE")" 2>/dev/null; then
    echo "agent is not running" >&2
    exit 1
fi

kill -HUP "$(cat "$PID_FILE")"
echo "reload signal sent; new config takes effect on the next turn (see agent.log)"
