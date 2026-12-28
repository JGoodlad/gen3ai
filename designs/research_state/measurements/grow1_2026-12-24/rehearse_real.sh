#!/usr/bin/env bash
# launch_driver.sh on the CPU with the REAL launcher and trainer, in a scratch directory (never models/):
#   rehearse_real.sh <scratch dir>  > rehearse_real.log        about 90 minutes at nice 19; the same command continues
# Student 1 through its whole life: leg a (its trainer SIGKILLed after the first checkpoint: the launcher's own restart; then the launcher
# itself killed: HOLD), `resume`, then legs b and c. Only what a CPU needs differs from the registered argvs (--debug, small rollouts, thousands of
# steps) plus §3.4's one-line alternative, without which a student of 9,000 steps never meets a network and leg b is refused.
# Real: the argv files' filling, the dry runs, the guards against the pin's checkout, the archive copies, the end records, the spend
# record. Stood in: the lease, nice 0, the card. $MAIN is this checkout: main does not hold the registration yet.
set -u
S=$1; HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd); mkdir -p "$S/argv" "$S/models" "$S/w" "$S/students"
export GROW1_MODELS=$S/models GROW1_W=$S/w GROW1_STUDENTS=$S/students GROW1_ARGV_DIR=$S/argv GROW1_SETTLE_S=5 GROW1_LIVE_S=30 GROW1_POLL_S=2 GROW1_B_STEPS=3000 GROW1_C_STEPS=7000 GROW1_DEVICE="cpu --debug --batch-size 256"
CPU='s/--device cuda/--device cpu --debug --rollout-target-samples 1024/; s/--checkpoint-every-steps 1000000/--checkpoint-every-steps 3000/'
sed "$CPU; s/--batch-size 1024 --grad-accum-steps 2/--batch-size 256 --grad-accum-steps 1/; s/--steps 20000000/--steps 9000/; s/--stable-opponent-selfplay-share 1.0/& --self-play-start-wr -0.2 --self-play-full-wr -0.1/" "$HERE/argv_stage_a_s5501.txt" > "$S/argv/argv_stage_a_s5501.txt"
for l in b c; do sed "$CPU; s/--grad-accum-steps 64/--grad-accum-steps 4 --batch-size 256/; s/--n-epochs 10/--n-epochs 1/; s/--magnet-anneal-steps 10000000/--magnet-anneal-steps 2000/; s|/home/goodlad/dev/gen3ai/models/rb_grow1|$S/models/rb_grow1|" "$HERE/argv_stage_${l}_s5501.txt" > "$S/argv/argv_stage_${l}_s5501.txt"; done
. "$HERE/launch_driver.sh"
MAIN=$(git -C "$HERE" rev-parse --show-toplevel); export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1
CPUS=$(PYTHONPATH=$MAIN/src "$PY" -m utils.core_split agent-cpus); TOKF=/dev/null; OWNER=rehearsal
leased() { return 0; }
want_of() { printf '%s\n' "$PIN  (source: pin_commit)" "torch 2.8.0+cu126"; case "$1" in a) echo "role        : FRESH";; b) echo "role        : FORK of $MODELS/rb_grow1a_s5501";; c) echo "role        : FORK of $MODELS/rb_grow1b_s5501";; esac; }
eval "real_$(declare -f dry)"                      # the driver's dry run, at this shell's models directory
dry() { local keep=$PY; ( env() { shift 4; command env CUDA_VISIBLE_DEVICES="" GEN3AI_MODELS_DIR="$MODELS" "$@"; }; real_dry "$@" ) || exit 1; PY=$keep; }
start_launcher() {
  ( cd "$MAIN" || exit 1; export PYTHONPATH="$MAIN/src" GEN3AI_MODELS_DIR="$MODELS"
    launch "$1" "$2" "$3" nice -n 19 taskset -c "$CPUS" "$MAIN/scripts/ops/mem_cap.sh" --max-run-s 5400 16 "$PY" -m main.launcher $(cat "$AF"); exit "$RC" )
}
killer() {  # after the first checkpoint: SIGKILL the trainer; after the second: end the launcher
  local G="$W/a_s1" RUN="$MODELS/rb_grow1a_s5501" pid done1=0
  while [ ! -e "$S/killer.done" ] && [ ! -e "$G.void" ]; do
    pid=$(sed -n 's/.*Child PID \([0-9][0-9]*\) started.*/\1/p' "$G.launcher.log" 2>/dev/null | tail -1)
    if [ $done1 = 0 ] && grep -q 'record: OK' "$G.first_save.log" 2>/dev/null; then say "REHEARSAL: SIGKILL the trainer $pid"; kill -KILL "$pid"; done1=$pid; fi
    if [ $done1 != 0 ] && [ "$pid" != "$done1" ] && [ "$(newest "$RUN")" -ge 6000 ]; then say "REHEARSAL: SIGKILL the launcher's whole process group"; date > "$S/killer.done"; kill -KILL -- "-$(ps -o pgid= -p "$pid" | tr -d ' ')"; fi
    sleep 1
  done
}
if [ ! -f "$W/end_a_s1.json" ]; then
  if [ ! -e "$S/killer.done" ]; then killer & ( leg a 1 ); say "REHEARSAL: leg a ended with exit $? (1 = HOLD, expected)"; wait; fi
  ( leg a 1 ); say "REHEARSAL: the same command on an unfinished run: exit $? (1 = HOLD, expected)"
  ( resume a 1 "$(newest "$MODELS/rb_grow1a_s5501")" ) || { say "REHEARSAL FAILED at the resume"; exit 1; }
fi
( leg a 1; leg b 1; leg c 1 ) || { say "REHEARSAL FAILED"; exit 1; }
say "REHEARSAL COMPLETE: $(spent_on 1) s of launches on student 1; hours $(hours "$(spent_on 1)" 1)"
sed "s|$S|<scratch>|g" "$W/driver.status"
