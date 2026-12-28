#!/usr/bin/env bash
# GROW-1's memory cell (DRAFT §6.2): the peak of the REAL trainer's process, with T2, the teacher's slot, the five opponents'
# slots and the distillation update resident together, over whole cycles. The separate cells of gpu_cells.sh cannot give it.
#
#   GEN3AI_GPU_LEASE_TOKEN=... GROW1_CELL_APPROVED_BY="<who, when>" mem_cell.sh <out-dir>      # on the card, from a nice-0 shell
#   QUICK=1 mem_cell.sh <out-dir>                 # the CODE PATH on the CPU under --debug at a tiny shape; the numbers mean nothing
#
# In order, each one process of THIS checkout's trainer, started through smoke_entry.py (a backgrounded argv never names it):
#   cycle_a       argv_stage_a_s5501.txt as a launch hands it to its child; only the step target (SIX whole cycles) and the run's
#                 name differ. At a commit T2 has not met: 25 to 45 min of cold compile (the opponents split T2 into FOUR slot
#                 groups where collect256 had two), 6 of learner compile and fit check, 6 of cycles: 40 to 60 min; about 15 when
#                 the commit's graphs are cached. Wall bound 90 min
#   cycle_a_1024  only if cycle_a does not fit (mem_cell.py read says NOFIT): micro-batch 1,024 with accumulation 2, the page's
#                 declared answer. About 20 min
#   cycle_b       stage B: argv_stage_b_s5501.txt forked from the file cycle_a* left, FOUR cycles, the anchor's slot resident.
#                 About 18 min. Wall bound 50 min. A fork cannot change its micro-batch, so it runs at the one stage A ended on
# 60 to 80 min in all, 20 more if the first does not fit. The throwaway models stay in <out-dir>/models (about 0.6 GB): delete them
# by hand after the reading. Nothing is written under the archive's models/. Exit 0 = every bar holds; 11 = HOLD.
set -u
OUT=${1:?usage: mem_cell.sh <out-dir>}
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
WT=$(git -C "$HERE" rev-parse --show-toplevel) || exit 1
PY=${GEN3AI_PYTHON:-$HOME/miniconda3/envs/gen3ai_torch28/bin/python3}
QUICK=${QUICK:-0}
mkdir -p "$OUT/models" || exit 5
OUT=$(cd "$OUT" && pwd)
hold() { echo "[mem cell] HOLD: $*" | tee -a "$OUT/queue.log"; exit 11; }
case "$OUT/" in */dev/gen3ai/models/*) hold "$OUT is inside the run archive" ;; esac
cd "$WT" || exit 1
export PYTHONPATH=$WT/src PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 GEN3AI_MODELS_DIR=$OUT/models
if [ "$QUICK" = 1 ]; then
  export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1
  CPUS=$("$PY" -m utils.core_split agent-cpus) || hold "no agent cores"
  run() { nice -n 19 taskset -c "$CPUS" scripts/ops/mem_cap.sh --max-run-s 3000 12 "$PY" "$HERE/smoke_entry.py" "${@:2}"; }
else
  [ -n "${GROW1_CELL_APPROVED_BY:-}" ] || hold "no approval named (GROW1_CELL_APPROVED_BY): this cell trains throwaway updates"
  [ -n "${GEN3AI_GPU_LEASE_TOKEN:-}${GEN3AI_GPU_LEASE_TOKEN_FILE:-}" ] || hold "no GPU lease token (root rule 5)"
  [ "${CUDA_VISIBLE_DEVICES-unset}" != "" ] || hold "CUDA_VISIBLE_DEVICES is empty: this shell hides the card"
  [ "$(nice)" -le 10 ] || hold "this shell runs at nice $(nice)"
  [ -z "$(git status --porcelain --untracked-files=no)" ] || hold "$WT has modified files: its graphs would not be the launch's"
  CPUS=$("$PY" -m utils.core_split trainer-cpus) || hold "no trainer cores"
  # the launcher's allocator setting for every child; the numeric libraries as a launch leaves them
  export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
  run() { taskset -c "$CPUS" scripts/ops/gpu_lock.sh scripts/ops/mem_cap.sh --max-run-s "$1" 44 "$PY" "$HERE/smoke_entry.py" "${@:2}"; }
fi
echo "[mem cell] commit $(git rev-parse HEAD) quick=$QUICK cpus $CPUS approved by '${GROW1_CELL_APPROVED_BY:-}' start $(date '+%F %T')" | tee -a "$OUT/queue.log"

cell() {  # cell <name> <bound s> <stage a|b> [<micro-batch 1024>]: its exit code is recorded, the reading judges it
  local name=$1 bound=$2 stage=$3 micro=${4:-2048} t0 rc argv
  # the same command again continues: a cell that ended with 0 and left its final is read again, never run again
  if [ "$(cat "$OUT/$name.rc" 2>/dev/null)" = 0 ] && [ -f "$OUT/models/rb_grow1cell_$name/final_model.zip" ]; then echo "[mem cell] $name already ran" | tee -a "$OUT/queue.log"; return; fi
  [ ! -e "$OUT/models/rb_grow1cell_$name" ] || hold "$OUT already holds $name"
  mapfile -t argv < <("$PY" "$HERE/mem_cell.py" argv "$stage" --name "$name" --out "$OUT" --micro "$micro" $([ "$QUICK" = 1 ] && echo --quick))
  [ "${#argv[@]}" -gt 20 ] || hold "no argv for $name"
  printf '%s\n' "${argv[*]}" > "$OUT/$name.argv.txt"
  t0=$(date +%s); run "$bound" "${argv[@]}" > "$OUT/$name.log" 2>&1 < /dev/null; rc=$?
  echo "$rc" > "$OUT/$name.rc"
  echo "[mem cell] $name rc=$rc wall_s=$(( $(date +%s) - t0 )) end $(date '+%F %T')" | tee -a "$OUT/queue.log"
}
verdict() { "$PY" "$HERE/mem_cell.py" read "$OUT" "$1" $([ "$QUICK" = 1 ] && echo --quick) | tee -a "$OUT/reading.log"; return "${PIPESTATUS[0]}"; }

A=cycle_a
cell cycle_a 5400 a; verdict cycle_a; RC=$?
if [ $RC -eq 3 ]; then
  A=cycle_a_1024
  cell cycle_a_1024 3900 a 1024; verdict cycle_a_1024; RC=$?
fi
[ $RC -eq 0 ] || hold "$A: see $OUT/reading.log"
cell cycle_b 3000 b; verdict cycle_b || hold "cycle_b: see $OUT/reading.log"
echo "[mem cell] DONE: stage A at $A, stage B fits behind it; $(date '+%F %T')" | tee -a "$OUT/queue.log"
