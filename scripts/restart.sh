#!/usr/bin/env bash
# Restart the agent: stop, then start again.
set -euo pipefail
DIR=$(cd "$(dirname "$0")" && pwd)

"$DIR/stop.sh"
"$DIR/start.sh"
