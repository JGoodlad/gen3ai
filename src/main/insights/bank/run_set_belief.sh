#!/usr/bin/env bash
# One stage of the SET-BELIEF test, with the code of the models' training pin, on the CPU, at low priority on the
# agent cores, under a memory cap. Resumable: every stage skips what exists.
#   run_set_belief.sh index   <out dir> [every_nth_game]
#   run_set_belief.sh forward <out dir> <seed>
#   run_set_belief.sh score   <out dir>
# GB (default 12) is the memory cap; MAX_S, when set, declares a job of at most that many seconds (the short lane).
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
MAIN="$(cd "$HERE/../../../.." && pwd)"      # this checkout: mem_cap.sh and core_split
PIN="${GEN3AI_BANK_PIN:-$HOME/.cache/gen3ai/h1_opp_t/pin_9e97cad5}"
PY="${GEN3AI_PYTHON:-$HOME/miniconda3/envs/gen3ai_torch28/bin/python3}"
STAGE="$1"; shift
case "$STAGE" in index|forward|score) ;; *) echo "stage must be index, forward or score" >&2; exit 2;; esac
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
CPUS=$(PYTHONPATH="$MAIN/src" "$PY" -m utils.core_split agent-cpus)
cd "$PIN"
export PYTHONPATH="$PWD/src"
LANE=()
[ -n "${MAX_S:-}" ] && LANE=(--max-s "$MAX_S")
exec "$MAIN/scripts/ops/mem_cap.sh" "${LANE[@]}" "${GB:-12}" nice -n 19 taskset -c "$CPUS" "$PY" "$HERE/set_belief_$STAGE.py" "$HERE" "$@"
