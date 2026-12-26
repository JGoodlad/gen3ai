#!/usr/bin/env bash
# One step of the SET-BELIEF test's Stage B, with the code of the models' training pin, on the CPU, at low priority on
# the agent cores, under a memory cap. Resumable: every step skips what exists.
#   run_stage_b.sh table   <stage A dir> <stage B dir>
#   run_stage_b.sh public  <stage A dir> <stage B dir> <live_reader binary>
#   run_stage_b.sh selfspec <stage A dir> <stage B dir> <live_reader binary>
#   run_stage_b.sh score   <stage A dir> <stage B dir>
#   run_stage_b.sh addenda <stage A dir> <stage B dir>        (Amendment 8; no forward)
# GB (default 8) is the memory cap; MAX_S, when set, declares a job of at most that many seconds (the short lane).
# The live_reader must be built from the PIN's Rust sources (Amendment 5.3 of the rule): its stamp counts the
# Cargo.lock cargo writes, which the pin lacks, so it runs with POKESIM_ALLOW_STALE_BUILD=1 and the pin's data.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
MAIN="$(cd "$HERE/../../../.." && pwd)"      # this checkout: mem_cap.sh and core_split
PIN="${GEN3AI_BANK_PIN:-$HOME/.cache/gen3ai/h1_opp_t/pin_9e97cad5}"
PY="${GEN3AI_PYTHON:-$HOME/miniconda3/envs/gen3ai_torch28/bin/python3}"
STEP="$1"; shift
case "$STEP" in table|public|selfspec|score|addenda) ;; *) echo "step must be table, public, selfspec, score or addenda" >&2; exit 2;; esac
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
if [ "$STEP" = public ] || [ "$STEP" = selfspec ]; then
  export POKESIM_LIVE_READER_BIN="$3" POKESIM_ALLOW_STALE_BUILD=1 POKESIM_DATA_DIR="$PIN/data/pokemon"
  set -- "$1" "$2"                                  # the binary is the reader's, not the script's
fi
CPUS=$(PYTHONPATH="$MAIN/src" "$PY" -m utils.core_split agent-cpus)
cd "$PIN"
export PYTHONPATH="$PWD/src"
LANE=()
[ -n "${MAX_S:-}" ] && LANE=(--max-s "$MAX_S")
exec "$MAIN/scripts/ops/mem_cap.sh" "${LANE[@]}" "${GB:-8}" nice -n 19 taskset -c "$CPUS" "$PY" "$HERE/stage_b_$STEP.py" "$HERE" "$@"
