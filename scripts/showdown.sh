#!/usr/bin/env bash
# `npm run showdown -- 9XXX`: one local Showdown server of your own, started the one way ours are (no outgoing connection,
# its own config and logs, loopback). src/utils/showdown_server.py says what that is; Ctrl-C stops it.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export PYTHONPATH="$ROOT/src"
exec "${GEN3AI_PYTHON:-$HOME/miniconda3/envs/gen3ai_torch28/bin/python3}" -m utils.showdown_server "$@"
