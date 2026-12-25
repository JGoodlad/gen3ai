#!/usr/bin/env bash
# The GPU cells that confirm the throughput levers built on 2026-12-24 (README.md §4). Each cell is the frozen
# suite's UPDATE phase (`gpu_bench_suite _phase`: the learner's real train() at production's shape, compiled and
# gated as a launch compiles it, one and three passes) with ONE thing added to the trainer argv.
#
#   gpu_cells.sh <out-dir> <cell> [<cell> ...]        # on the card: needs the GPU lease (root CLAUDE.md rule 5)
#   QUICK=1 gpu_cells.sh <out-dir> <cell> ...          # the CODE PATH on the CPU at tiny shapes; numbers mean nothing
#
# Cells:  u_base     production, bf16 (the reference; the review's cell 1 at the same commit serves too)
#         u_blocks   + --edge-bias-assembly blocks
#         u_filter25 + --adv-filter-fraction 0.25 --grad-accum-steps 12  (12 kept micro-batches, one step a pass)
#         u_filter25_blocks   both
# Read each cell's JSON: train.marginal_epoch_s (seconds per extra pass), train.update_s_est, peak_reserved_mib,
# gate.verdict. Nice 0 on the TRAINER cores on the card (as a launch runs); nice 19 on the agent cores under QUICK.
set -u
OUT=${1:?usage: gpu_cells.sh <out-dir> <cell> [<cell> ...]}; shift
WT=$(git rev-parse --show-toplevel) || exit 1
PY=${GEN3AI_PYTHON:-$HOME/miniconda3/envs/gen3ai_torch28/bin/python3}
QUICK=${QUICK:-0}
mkdir -p "$OUT"
cd "$WT" || exit 1
export PYTHONPATH=$WT/src
# the filtered cells type their accumulation: 12 kept micro-batches at production's shape, 1 at QUICK's 32 rows
if [ "$QUICK" = 1 ]; then
  export CUDA_VISIBLE_DEVICES=""
  CPUS=$("$PY" -m utils.core_split agent-cpus); DEVICE=cpu; FILTER_ACCUM=1
else
  CPUS=$("$PY" -m utils.core_split trainer-cpus); DEVICE=cuda; FILTER_ACCUM=12
fi
echo "[cells] commit $(git rev-parse HEAD) device $DEVICE cpus $CPUS start $(date '+%F %T')" | tee -a "$OUT/queue.log"
for CELL in "$@"; do
  case "$CELL" in
    u_base)   EXTRA="" ;;
    u_blocks) EXTRA="--edge-bias-assembly blocks" ;;
    u_filter25) EXTRA="--adv-filter-fraction 0.25 --grad-accum-steps $FILTER_ACCUM" ;;
    u_filter25_blocks) EXTRA="--adv-filter-fraction 0.25 --grad-accum-steps $FILTER_ACCUM --edge-bias-assembly blocks" ;;
    *) echo "[cells] unknown cell $CELL" | tee -a "$OUT/queue.log"; exit 2 ;;
  esac
  "$PY" - "$OUT" "$CELL" "$EXTRA" "$DEVICE" "$QUICK" <<'PYEOF'
import json, sys
from agents.training.gpu_bench_suite import PRODUCTION_ARGV, phase_config
out, cell, extra, device, quick = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4], sys.argv[5] == "1"
cfg = phase_config("update_bf16", quick, device, out)          # the suite's own update cell, then one change
cfg.update(name=cell, argv=(PRODUCTION_ARGV + " " + extra).strip(), out=f"{out}/{cell}.json")
if "--grad-accum-steps" in extra:                              # the cell's own accumulation, not the suite's
    cfg["grad_accum"] = int(extra.split("--grad-accum-steps")[1].split()[0])
json.dump(cfg, open(f"{out}/{cell}.cfg.json", "w"), indent=1)
PYEOF
  T0=$(date +%s)
  if [ "$QUICK" = 1 ]; then
    nice -n 19 taskset -c "$CPUS" scripts/ops/mem_cap.sh --max-run-s 3000 8 \
      "$PY" -u -m agents.training.gpu_bench_suite _phase update_bf16 "$OUT/$CELL.cfg.json" > "$OUT/$CELL.log" 2>&1; RC=$?
  else
    taskset -c "$CPUS" scripts/ops/gpu_lock.sh scripts/ops/mem_cap.sh --max-run-s 1500 40 \
      "$PY" -u -m agents.training.gpu_bench_suite _phase update_bf16 "$OUT/$CELL.cfg.json" > "$OUT/$CELL.log" 2>&1; RC=$?
  fi
  echo "[cells] $CELL rc=$RC wall_s=$(( $(date +%s) - T0 )) end $(date '+%F %T')" | tee -a "$OUT/queue.log"
  [ $RC -eq 0 ] || { echo "[cells] HOLD: $CELL rc=$RC (see $OUT/$CELL.log)" | tee -a "$OUT/queue.log"; exit 11; }
done
echo "[cells] QUEUE DONE $(date '+%F %T')" | tee -a "$OUT/queue.log"
