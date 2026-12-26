#!/usr/bin/env bash
# E4 of the EXPLOSION test: one model over banked past-self games, with the code of ITS training pin, on the CPU,
# at low priority on the agent cores, under a memory cap. Resumable.
#   run_e4.sh forward <out dir> <tag> <pin dir> <checkpoint zip> <runs,comma,separated> <min step>
#   run_e4.sh score   <out dir>                       (pure numpy; any pin)
# GB (default 6) is the memory cap.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
MAIN="$(cd "$HERE/../../../.." && pwd)"      # this checkout: mem_cap.sh and core_split
PY="${GEN3AI_PYTHON:-$HOME/miniconda3/envs/gen3ai_torch28/bin/python3}"
STAGE="$1"; shift
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
CPUS=$(PYTHONPATH="$MAIN/src" "$PY" -m utils.core_split agent-cpus)
case "$STAGE" in
  forward)
    OUT="$1"; TAG="$2"; PIN="$3"; CKPT="$4"; RUNS="$5"; MIN="$6"
    cd "$PIN"
    export PYTHONPATH="$PWD/src"
    exec "$MAIN/scripts/ops/mem_cap.sh" "${GB:-6}" nice -n 19 taskset -c "$CPUS" "$PY" "$HERE/e4_forward.py" "$HERE" "$OUT" "$TAG" "$CKPT" "$RUNS" "$MIN";;
  score)
    exec "$MAIN/scripts/ops/mem_cap.sh" "${GB:-6}" nice -n 19 taskset -c "$CPUS" "$PY" "$HERE/e4_score.py" "$HERE" "$@";;
  *) echo "stage must be forward or score" >&2; exit 2;;
esac
