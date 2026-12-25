#!/usr/bin/env bash
# The Chrome add-on's box half (src/main/assist/README.md), one command each:
#     scripts/assist.sh --lan     start the service, reachable from the home network (without --lan: this machine only)
#     scripts/assist.sh token     print the token the add-on's settings page asks for
#     scripts/assist.sh zip       write the add-on's zip for the laptop
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PY="${GEN3AI_PYTHON:-$HOME/miniconda3/envs/gen3ai_torch28/bin/python3}"
export PYTHONPATH="$ROOT/src" CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS="${OMP_NUM_THREADS:-2}"
if [ "${1:-}" = zip ]; then
    shift
    exec "$PY" -m main.assist.package "$@"
fi
exec nice -n 10 "$PY" -m main.assist "$@"
