#!/usr/bin/env bash
# X78's CPU smoke (PREREG §10): the registered lever through the arm's pin's own trainer under --debug, in a SCRATCH models
# directory, never models/. RESUMABLE by markers in $W/done. It writes exit codes to $W/smoke.status; smoke_check.py reads the records.
#   first    fresh, to 16,384 steps, a checkpoint every 4,096, SIGKILLed at its 3rd update
#   restart  main's launcher's own resume role from the checkpoint its code names, to 16,384 (its final)
#   off_pin / off_arm   the SAME argv without the lever, one seed, 8,192 steps, at BOUNDARY-1's pin and at the arm's pin: the finals
#            must hold the same bytes, tensor for tensor (the filter's commit changes nothing when it is off)
#   play     main.h2h at BOUNDARY-1's pin (where the looks play): the filtered final against a banked 50M control file, 2 pairs, one
#            engine on the CPU, into a scratch ledger. PROVES THE PATH; its scores are never read
# The debug shape keeps the registered arithmetic: 32 micro-batches a rollout, 8 kept, --grad-accum-steps 8 (production: 48, 12, 8).
set -u
MAIN=${X78_SMOKE_MAIN:-/home/goodlad/dev/gen3ai}
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
W=${X78_SMOKE_DIR:-/home/goodlad/.cache/gen3ai/x78_smoke}
ARM_PIN=/home/goodlad/dev/gen3ai-worktrees/x78_pin; ARM_SHA=57f25b6fcc9cd223d7a6a6d8051a3128039f5626
B1_PIN=/home/goodlad/dev/gen3ai-worktrees/b1_look_pin; B1_SHA=15136b61634b667bb9da5ccc6647ff9265238829
PY=/home/goodlad/miniconda3/envs/gen3ai_torch28/bin/python3
mkdir -p "$W/models" "$W/logs" "$W/done" "$W/ledger"
say() { printf '%s X78SMOKE: %s\n' "$(date '+%F %T')" "$*" >> "$W/smoke.status"; }
for t in "$ARM_PIN $ARM_SHA" "$B1_PIN $B1_SHA"; do set -- $t
  [ "$(git -C "$1" rev-parse HEAD)" = "$2" ] || { say "HOLD: $1 is not at $2"; exit 5; }
  [ -z "$(git -C "$1" status --porcelain --untracked-files=no)" ] || { say "HOLD: $1 has modified tracked files"; exit 5; }
done
CPUS=$(PYTHONPATH=$MAIN/src "$PY" -m utils.core_split agent-cpus) || { say "HOLD: no agent cores"; exit 5; }
mapfile -t LEVER < <("$PY" -c 'import json,sys; print("\n".join(json.load(open(sys.argv[1]))["lever"]))' "$HERE/fresh_arm_x78.json")
[ "${#LEVER[@]}" = 4 ] || { say "HOLD: not the lever's four tokens"; exit 5; }
BASE=(--arch production --ent-coef 0.0125 --behaviour-check warn)
DBG=(--debug --rollout-target-samples 4096 --batch-size 128 --n-epochs 2 --checkpoint-every-steps 4096 --device cpu)

low() {  # low <pin dir> <max s> <GB> <log> <env...> -- <cmd...>
  local pin=$1 max=$2 gb=$3 log=$4; shift 4; local envs=()
  while [ "$1" != "--" ]; do envs+=("$1"); shift; done; shift
  ( cd "$pin" && env CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="$pin/src" \
      GEN3AI_MODELS_DIR="$W/models" "${envs[@]}" nice -n 19 taskset -c "$CPUS" \
      "$MAIN/scripts/ops/mem_cap.sh" --max-run-s "$max" "$gb" "$@" ) >> "$W/logs/$log" 2>&1 < /dev/null
}
step() { [ -e "$W/done/$1" ]; }
mark() { date '+%F %T' > "$W/done/$1"; }
RUN=$W/models/rb_x78smoke
FIRST=("${BASE[@]}" "${LEVER[@]}" "${DBG[@]}" --steps 16384 --seed 9401 --run-name rb_x78smoke)

if ! step first; then
  rm -rf "$RUN"
  low "$ARM_PIN" 3000 10 first.log X78_SMOKE_SIGKILL_AT_UPDATE=3 -- "$PY" "$HERE/smoke_entry.py" "${FIRST[@]}"; rc=$?
  say "first: exit $rc (a kill is expected); latest.txt -> $(cat "$RUN/latest.txt" 2>/dev/null)"
  [ "$rc" != 0 ] && [ -s "$RUN/latest.txt" ] || { say "HOLD: first left no checkpoint, or was not killed"; exit 4; }
  mark first
fi
if ! step restart; then
  mapfile -t CHILD < <(PYTHONPATH=$MAIN/src CUDA_VISIBLE_DEVICES="" nice -n 19 taskset -c "$CPUS" "$PY" - "$RUN" "${FIRST[@]}" <<'EOF'
import sys
from main.launcher.checkpoint import find_latest_checkpoint, resume_child_args
run, args = sys.argv[1], sys.argv[2:]
ckpt = find_latest_checkpoint(run_dir=run)
if ckpt is None:
    sys.exit("no resumable checkpoint")
print("\n".join(resume_child_args(args, ckpt, run)[0]))
EOF
)
  [ "${#CHILD[@]}" -gt 0 ] || { say "HOLD: main's launcher code names no checkpoint"; exit 4; }
  printf '%s\n' "${CHILD[@]}" > "$W/logs/restart.childargv.txt"
  low "$ARM_PIN" 3000 10 restart.log X=1 -- "$PY" "$HERE/smoke_entry.py" "${CHILD[@]}"; rc=$?
  say "restart: exit $rc"; [ "$rc" = 0 ] || { say "HOLD: the restart did not finish"; exit 4; }
  mark restart
fi
for who in pin arm; do
  if ! step off_$who; then
    P=$B1_PIN; [ $who = pin ] || P=$ARM_PIN
    rm -rf "$W/models/rb_x78off_$who"
    low "$P" 3000 10 off_$who.log X=1 -- "$PY" "$HERE/smoke_entry.py" "${BASE[@]}" "${DBG[@]}" --steps 8192 --seed 9402 --run-name rb_x78off_$who; rc=$?
    say "off_$who: exit $rc"; [ "$rc" = 0 ] || { say "HOLD: off_$who did not finish"; exit 4; }
    mark off_$who
  fi
done
if ! step play; then
  BANKED=$(ls "$MAIN"/models/rb_b1c_s5101/checkpoints/checkpoint_5000????_steps.zip | head -1)
  "$PY" - "$RUN/final_model.zip" "$BANKED" > "$W/cells_plan.json" <<'EOF'
import json, sys
print(json.dumps([sys.argv[1:]]))
EOF
  low "$B1_PIN" 3000 16 play.log X=1 -- "$PY" -m main.h2h play-many --cells "$W/cells_plan.json" --pairs 2 --batch-pairs 2 --panel forum72 --seed 0 \
      --device cpu --purpose audit --label x78_smoke --oracle-reveal-mode off --threads 1 --torch-threads 1 --out "$W/ledger"; rc=$?
  say "play: exit $rc"; [ "$rc" = 0 ] || { say "HOLD: play failed"; exit 4; }
  mark play
fi
say "SMOKE COMPLETE"
