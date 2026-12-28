#!/usr/bin/env bash
# GROW-1's sizing cells (DRAFT registration §6): memory and time of a DISTILLING student at each candidate size, on
# the card. About 50 minutes for the default list. Each cell is one process of the frozen GPU benchmark suite's
# update or collect phase with the student's argv (gpu_cells.py says what each adds).
#
#   gpu_cells.sh <out-dir> [<cell> ...]                # on the card: needs the GPU lease (root CLAUDE.md rule 5)
#   QUICK=1 gpu_cells.sh <out-dir> [<cell> ...]        # the CODE PATH on the CPU at tiny shapes; numbers mean nothing
#
# Cells (default list: d256 d384 collect256; ≈ 6 + 7 + 35 min; collect256's T2 cold-compiles 6 graphs, ≈ 25 min):
#   d256        our design at 256 wide x 3 (6.26M): the distillation update, micro-batch 2,048, NO accumulation, 1 and 2 passes
#   d384        our design at 384 wide x 3 (11.6M): the same at micro-batch 1,024 (the review's fit estimate)
#   dplain256   PLAIN-1's arm (256 wide, plain tokens, 3.87M): the same as d256 (run it if PLAIN-1 picks the plain student)
#   ppo256      our design at 256 wide under PPO at production's shape (accumulation 32): the reference, and stage B's cost
#   collect256  the real trainer collecting for a 256-wide student with the nominated final as its teacher: T2's teacher
#               slot group (capture, parity), the teacher's pass per rollout, env steps per second
# Read each cell's JSON: train.marginal_epoch_s (seconds per pass), train.update_s_est, peak_reserved_mib, gate.verdict;
# collect: summary.env_steps_per_s_median and the trainer log's teacher/forward_ms. A cell that does not fit records
# `oom` and exits 0. Nice 0 on the TRAINER cores on the card (as a launch runs); nice 19 on the agent cores under QUICK.
set -u
OUT=${1:?usage: gpu_cells.sh <out-dir> [<cell> ...]}; shift
[ $# -gt 0 ] || set -- d256 d384 collect256
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
WT=$(git -C "$HERE" rev-parse --show-toplevel) || exit 1
MAIN=/home/goodlad/dev/gen3ai
PY=${GEN3AI_PYTHON:-$HOME/miniconda3/envs/gen3ai_torch28/bin/python3}
QUICK=${QUICK:-0}
TEACHER=${GROW1_TEACHER:-$MAIN/models/rb_x74_swapdose_s7371/final_model.zip}
mkdir -p "$OUT"
cd "$WT" || exit 1
export PYTHONPATH=$WT/src
# the STUDENT as the draft proposes it: our design at the wider trunk, NO ride-along heads (6,258,079 and 11,610,911
# trained parameters; the frozen suite's own cells add X26's detached heads, 9.5M at 256 wide, which a student has not)
OURS256="--arch production --d-model 256 --trunk-ffn-dim 512"
OURS384="--arch production --d-model 384 --trunk-ffn-dim 768"
PLAIN256="--arch production --ent-coef 0.0125 $("$PY" -c 'import json,sys; print(" ".join(json.load(open(sys.argv[1]))["lever"]))' "$HERE/../plain1_2026-12-24/fresh_arm_plain1.json")"
# stage A's proposed recipe: NO accumulation, TWO passes (so each distillation cell's update_s_est is that recipe's)
DISTIL="--grad-accum-steps 1 --n-epochs 2"
if [ "$QUICK" = 1 ]; then
  export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1   # one thread: a CPU cell beside a live run never oversubscribes the agent cores
  CPUS=$("$PY" -m utils.core_split agent-cpus); Q=(--quick)
  run() { nice -n 19 taskset -c "$CPUS" scripts/ops/mem_cap.sh --max-run-s 3000 10 "$PY" -u "$HERE/gpu_cells.py" "$@"; }
else
  CPUS=$("$PY" -m utils.core_split trainer-cpus); Q=()
  # the wall bound is the frozen suite's for the cell's phase (gpu_cells.py bound): a flat 1,500 s killed collect256 in T2
  run() { local BOUND; BOUND=$("$PY" "$HERE/gpu_cells.py" bound "$1") || return 2
          taskset -c "$CPUS" scripts/ops/gpu_lock.sh scripts/ops/mem_cap.sh --max-run-s "$BOUND" 40 "$PY" -u "$HERE/gpu_cells.py" "$@"; }
fi
echo "[grow1 cells] commit $(git rev-parse HEAD) quick=$QUICK cpus $CPUS start $(date '+%F %T')" | tee -a "$OUT/queue.log"
for CELL in "$@"; do
  T0=$(date +%s)
  case "$CELL" in
    d256)       run update "$OUT/d256.json" --student "$OURS256 $DISTIL" --batch 2048 --accum 1 --epochs 1,2 "${Q[@]}" ;;
    d384)       run update "$OUT/d384.json" --student "$OURS384 $DISTIL" --batch 1024 --accum 1 --epochs 1,2 "${Q[@]}" ;;
    dplain256)  run update "$OUT/dplain256.json" --student "$PLAIN256 $DISTIL" --batch 2048 --accum 1 --epochs 1,2 "${Q[@]}" ;;
    ppo256)     run update "$OUT/ppo256.json" --student "$OURS256" --batch 2048 --accum 32 --epochs 1,3 --plain-ppo "${Q[@]}" ;;
    collect256) if [ "$QUICK" = 1 ]; then run collect "$OUT/collect256" --student "$OURS256 $DISTIL" "${Q[@]}";
                else run collect "$OUT/collect256" --student "$OURS256 $DISTIL" --teacher "$TEACHER" --obs-gap accept; fi ;;
    *) echo "[grow1 cells] unknown cell $CELL" | tee -a "$OUT/queue.log"; exit 2 ;;
  esac > "$OUT/$CELL.log" 2>&1
  RC=$?
  echo "[grow1 cells] $CELL rc=$RC wall_s=$(( $(date +%s) - T0 )) end $(date '+%F %T')" | tee -a "$OUT/queue.log"
  [ $RC -eq 0 ] || { echo "[grow1 cells] HOLD: $CELL rc=$RC (see $OUT/$CELL.log)" | tee -a "$OUT/queue.log"; exit 11; }
done
echo "[grow1 cells] QUEUE DONE $(date '+%F %T')" | tee -a "$OUT/queue.log"
