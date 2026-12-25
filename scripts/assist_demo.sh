#!/usr/bin/env bash
# The demo: a private Showdown server, a page with three buttons, the add-on's service and our opponents, on this box.
# One command; Ctrl-C stops everything it started. src/main/assist/demo.py says what it does.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PY="${GEN3AI_PYTHON:-$HOME/miniconda3/envs/gen3ai_torch28/bin/python3}"
export PYTHONPATH="$ROOT/src" CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS="${OMP_NUM_THREADS:-2}"
# Nice 0, on purpose: a person is waiting on every request, so the add-on outranks training (owner, 2026-12-25). It still
# keeps to the agent cores while a run is live (keep_off_the_trainer in src/main/assist/__main__.py).
exec nice -n 0 "$PY" -m main.assist.demo "$@"
