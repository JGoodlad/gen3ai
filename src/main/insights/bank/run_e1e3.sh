#!/usr/bin/env bash
# E1 and E3 of the EXPLOSION test, with the code of the models' training pin (its data facade), on the CPU, at low
# priority on the agent cores, under a memory cap. Resumable. No model forward (E3 reads SET-BELIEF Stage B's rows).
#   run_e1e3.sh count  <set-belief out dir> <explosion out dir>
#   run_e1e3.sh e1     <set-belief out dir> <explosion out dir>
#   run_e1e3.sh e3     <set-belief out dir> <explosion out dir>
# GB (default 8) is the memory cap; MAX_S, when set, declares a job of at most that many seconds (the short lane).
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
MAIN="$(cd "$HERE/../../../.." && pwd)"      # this checkout: mem_cap.sh and core_split
PIN="${GEN3AI_BANK_PIN:-$HOME/.cache/gen3ai/h1_opp_t/pin_9e97cad5}"
PY="${GEN3AI_PYTHON:-$HOME/miniconda3/envs/gen3ai_torch28/bin/python3}"
STEP="$1"; shift
case "$STEP" in count) S=e1_count;; e1) S=e1_score;; e3) S=e3_score;; *) echo "step must be count, e1 or e3" >&2; exit 2;; esac
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
CPUS=$(PYTHONPATH="$MAIN/src" "$PY" -m utils.core_split agent-cpus)
cd "$PIN"
export PYTHONPATH="$PWD/src"
LANE=()
[ -n "${MAX_S:-}" ] && LANE=(--max-s "$MAX_S")
exec "$MAIN/scripts/ops/mem_cap.sh" "${LANE[@]}" "${GB:-8}" nice -n 19 taskset -c "$CPUS" "$PY" "$HERE/$S.py" "$HERE" "$@"
