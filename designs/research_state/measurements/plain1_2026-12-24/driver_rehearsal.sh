#!/usr/bin/env bash
# Rehearsal of launch_driver.sh, CPU only, in a scratch directory (never models/):  driver_rehearsal.sh <scratch dir>
#   part 1  the driver's own `launch` around the REAL main.launcher at the pin: the registered argv of seed 5301 with only what a CPU
#           needs changed (--device cpu --debug and the smoke's shape, 8,000 steps). Proves the start check on a real child argv,
#           the weights guard at a real first save, and a clean end
#   part 2  a stand-in launcher whose child (a) lacks a registered token, (b) restarts from final_model_exception.zip, (c) restarts
#           from its own periodic checkpoint: a, b are VOID starts that stop its process group; c is sound
# The kit's check-run is not part of it (a --debug argv is not the registered one, which is what it refuses).
set -u
S=$1; HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
mkdir -p "$S/models" "$S/w"
export PLAIN1_MODELS=$S/models PLAIN1_W=$S/w PLAIN1_SETTLE_S=2
. "$HERE/launch_driver.sh"
MAIN=${PLAIN1_REHEARSE_MAIN:-$MAIN}
first_save() {
  local z; z=$(ls "$MODELS/rb_plain1_s$1"/checkpoints/checkpoint_*_steps.zip | sort -V | head -1)
  lane "$PY" "$REG/arm_guard.py" weights "$z" > "$W/first_save_s$1.weights.log" 2>&1 || { say "FIRST-SAVE s$1: FAIL"; return 1; }
  say "FIRST-SAVE s$1: weights guard OK on $(basename "$z")"
}
CPUS=$(PYTHONPATH=$MAIN/src "$PY" -m utils.core_split agent-cpus)
if [ ! -e "$S/part1.done" ]; then
  rm -rf "$MODELS/rb_plain1_s5301"
  A=$(sed 's/--device cuda/--device cpu --debug --rollout-target-samples 4096 --batch-size 256 --n-epochs 1/; s/--checkpoint-every-steps 1000000/--checkpoint-every-steps 4000/; s/--steps 50000000/--steps 8000/' "$REG/argv_plain1_s5301.txt")
  echo "$A" > "$S/argv_plain1_s5301.txt"; export PLAIN1_ARGV_DIR=$S     # part 1's child is held to part 1's argv
  say "REHEARSAL part 1: main.launcher $A"
  ( cd "$MAIN" || exit 1; export PYTHONPATH="$MAIN/src" CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 GEN3AI_MODELS_DIR="$S/models"
    launch 5301 1 nice -n 19 taskset -c "$CPUS" "$MAIN/scripts/ops/mem_cap.sh" --max-run-s 5400 16 "$PY" -m main.launcher $A; exit "$RC" )
  rc=$?
  say "part 1: launcher exit $rc, recorded step $(step_of "$MODELS/rb_plain1_s5301"), void marker $([ -e "$W/p1_s5301.void" ] && echo YES || echo no)"
  [ "$rc" = 0 ] && ended "$MODELS/rb_plain1_s5301" 8000 && date > "$S/part1.done"
fi
fake() {  # <seed> <child argv...>: a stand-in launcher: one child whose argv is given, alive for 25 s
  local s=$1; shift
  launch "$s" "$P" bash -c 'python3 -c "import time; time.sleep(25)" "$@" & echo "Child PID $! started"; wait' _ "$@"
  say "part 2 s$s phase $P: exit $RC, void marker $([ -e "$W/p${P}_s$s.void" ] && echo YES || echo no)"
}
unset PLAIN1_ARGV_DIR
REGTOK=$(sed 's/--restart-interval-hours 6 --pin-commit [0-9a-f]* //' "$REG/argv_plain1_s5302.txt")
mkdir -p "$MODELS/rb_plain1_s5302/checkpoints"
P=1; fake 5302 $(echo "$REGTOK" | sed 's/--no-damage-op //')
P=r; fake 5302 --model "$MODELS/rb_plain1_s5302/final_model_exception.zip" --steps 50000000
P=r; fake 5302 --model "$MODELS/rb_plain1_s5302/checkpoints/checkpoint_7000000_steps.zip" --steps 50000000
P=2; fake 5302 --model "$MODELS/rb_plain1_s5302/final_model.zip" --steps 100000000
say "REHEARSAL ENDED"
