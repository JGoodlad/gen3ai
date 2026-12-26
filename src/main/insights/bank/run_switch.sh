#!/usr/bin/env bash
# One step of the SWITCH test, with the code of the models' training pin, on the CPU, at low priority on the agent cores,
# under a memory cap. Resumable; a rows step ends by itself after MAX_MIN minutes (default 40): run it again.
#   run_switch.sh rows  <set-belief out dir> <switch out dir> public|selfspec <live_reader binary built from the pin>
#   run_switch.sh score <set-belief out dir> <switch out dir>
#   run_switch.sh seat  <set-belief out dir> <switch out dir>        (Amendment 2, after the score)
# GB (default 6) is the memory cap; MAX_S, when set, declares a job of at most that many seconds (the short lane).
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
MAIN="$(cd "$HERE/../../../.." && pwd)"      # this checkout: mem_cap.sh and core_split
PIN="${GEN3AI_BANK_PIN:-$HOME/.cache/gen3ai/h1_opp_t/pin_9e97cad5}"
PY="${GEN3AI_PYTHON:-$HOME/miniconda3/envs/gen3ai_torch28/bin/python3}"
STEP="$1"; shift
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
case "$STEP" in
  rows) export POKESIM_LIVE_READER_BIN="$4" POKESIM_ALLOW_STALE_BUILD=1 POKESIM_DATA_DIR="$PIN/data/pokemon"
        set -- "$1" "$2" "$3" ;;
  score|seat) ;;
  *) echo "step must be rows, score or seat" >&2; exit 2 ;;
esac
CPUS=$(PYTHONPATH="$MAIN/src" "$PY" -m utils.core_split agent-cpus)
cd "$PIN"
export PYTHONPATH="$PWD/src"
LANE=()
[ -n "${MAX_S:-}" ] && LANE=(--max-s "$MAX_S")
exec "$MAIN/scripts/ops/mem_cap.sh" "${LANE[@]}" "${GB:-6}" nice -n 19 taskset -c "$CPUS" "$PY" "$HERE/switch_$STEP.py" "$HERE" "$@"
