#!/usr/bin/env bash
# launch_driver.sh's own `launch` and watcher around the REAL main.launcher at the arm's pin, CPU only, in a scratch directory (never
# models/):  driver_rehearsal.sh <scratch dir>. Seed 5401's registered command with only what a CPU needs changed (--device cpu --debug, the smoke's
# shape, 16,384 steps, a checkpoint every 12,288: an update's scalars are written one rollout later, so the first save needs two updates). Real: the start check on a real child's argv, the lever guard and the line counts at a
# real first save (the child's lines read from the run's own launcher_child.full.log), a clean end, the counts again at the end.
# Not in it: the kit's check-run (it refuses a --debug command, as it must) and the pace (its tag is written only on the card).
set -u
S=$1; HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
mkdir -p "$S/models" "$S/w"
export X78_MODELS=$S/models X78_W=$S/w X78_SETTLE_S=2 X78_TARGET=16384 X78_ARGV_DIR=$S
. "$HERE/launch_driver.sh"
MAIN=${X78_REHEARSE_MAIN:-$MAIN}
checks() {  # <log stem> <launcher log>
  lane "$PY" "$REG/x78_guard.py" lever "$MODELS/rb_x78_s5401" --kept-rows 1024 > "$1.lever.log" 2>&1 || { say "$(basename "$1"): lever FAIL ($(grep -m1 PROBLEM "$1.lever.log"))"; return 1; }
  lane "$PY" "$REG/x78_guard.py" counts "$2" "$MODELS/rb_x78_s5401" > "$1.counts.log" 2>&1 || { say "$(basename "$1"): counts FAIL ($(grep -m1 PROBLEM "$1.counts.log"))"; return 1; }
  say "$(basename "$1"): lever OK, $(grep -m1 '^counts' "$1.counts.log")"
}
first_save() { checks "$W/first_save_s$1" "$2"; }
pace() { say "PACE s$1: not read on the CPU"; }
CPUS=$(PYTHONPATH=$MAIN/src "$PY" -m utils.core_split agent-cpus)
rm -rf "$MODELS/rb_x78_s5401"
A=$(sed 's/--device cuda/--device cpu --debug --rollout-target-samples 4096 --batch-size 128 --n-epochs 2/; s/--checkpoint-every-steps 1000000/--checkpoint-every-steps 12288/; s/--steps 50000000/--steps 16384/' "$REG/argv_x78_s5401.txt")
echo "$A" > "$S/argv_x78_s5401.txt"
say "REHEARSAL: main.launcher $A"
( cd "$MAIN" || exit 1; export PYTHONPATH="$MAIN/src" CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 GEN3AI_MODELS_DIR="$S/models"
  launch 5401 1 nice -n 19 taskset -c "$CPUS" "$MAIN/scripts/ops/mem_cap.sh" --max-run-s "${X78_REHEARSE_MAX_S:-5400}" 16 "$PY" -m main.launcher $A; exit "$RC" )
rc=$?
say "launcher exit $rc, recorded step $(step_of "$MODELS/rb_x78_s5401"), stopped by a guard: $([ -e "$W/1_s5401.void" ] && echo YES || echo no)"
checks "$W/end_s5401" "$W/1_s5401.launcher.log"
[ "$rc" = 0 ] && ended "$MODELS/rb_x78_s5401" && [ ! -e "$W/1_s5401.void" ] && say "DRIVER-REHEARSAL OK" || say "DRIVER-REHEARSAL FAILED"
