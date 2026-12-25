#!/usr/bin/env bash
# PLAIN-1's CPU smoke at the pin (PREREG §6): the plain arm's REGISTERED tokens (fresh_arm_plain1.json's lever) through
# the pin's own trainer under --debug, in a SCRATCH models directory, never models/. RESUMABLE by markers in $W/done.
#   first    fresh, to 16,000 steps, a checkpoint every 4,000, SIGKILLed at its 3rd update
#   restart  the launcher's own resume role from the checkpoint its code names, to 16,000 (its final)
#   phase2   the registered phase-2 form from that final (--model <run>/final_model.zip --steps N; --run-dir is what the launcher adds)
#   play     main.h2h: the plain final against a banked 50M control file (production), 4 pairs, one engine on the CPU, into a scratch ledger. PROVES THE PATH; its scores are never read
# It writes exit codes to $W/smoke.status; smoke_check.py reads the records.
set -u
MAIN=/home/goodlad/dev/gen3ai
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
W=${PLAIN1_SMOKE_DIR:-/home/goodlad/.cache/gen3ai/plain1_smoke}
PIN=${PLAIN1_PIN_DIR:-/home/goodlad/dev/gen3ai-worktrees/b1_look_pin}
PIN_SHA=15136b61634b667bb9da5ccc6647ff9265238829
PY=/home/goodlad/miniconda3/envs/gen3ai_torch28/bin/python3
mkdir -p "$W/models" "$W/logs" "$W/done" "$W/ledger"
say() { printf '%s PLAIN1SMOKE: %s\n' "$(date '+%F %T')" "$*" >> "$W/smoke.status"; }
[ "$(git -C "$PIN" rev-parse HEAD)" = "$PIN_SHA" ] || { say "HOLD: $PIN is not at the pin"; exit 5; }
[ -z "$(git -C "$PIN" status --porcelain --untracked-files=no)" ] || { say "HOLD: $PIN has modified tracked files"; exit 5; }
CPUS=$(PYTHONPATH=$MAIN/src "$PY" -m utils.core_split agent-cpus) || { say "HOLD: no agent cores"; exit 5; }
mapfile -t LEVER < <("$PY" -c 'import json,sys; print("\n".join(json.load(open(sys.argv[1]))["lever"]))' "$HERE/fresh_arm_plain1.json")
[ "${#LEVER[@]}" -gt 10 ] || { say "HOLD: no lever tokens"; exit 5; }
BASE=(--arch production --ent-coef 0.0125 --behaviour-check warn)

low() {  # low <max s> <GB> <log> <env...> -- <cmd...>
  local max=$1 gb=$2 log=$3; shift 3; local envs=()
  while [ "$1" != "--" ]; do envs+=("$1"); shift; done; shift
  env CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="$PIN/src" \
      GEN3AI_MODELS_DIR="$W/models" "${envs[@]}" nice -n 19 taskset -c "$CPUS" \
      "$MAIN/scripts/ops/mem_cap.sh" --max-run-s "$max" "$gb" "$@" >> "$W/logs/$log" 2>&1 < /dev/null
}
step() { [ -e "$W/done/$1" ]; }
mark() { date '+%F %T' > "$W/done/$1"; }
cd "$PIN" || exit 5
RUN=$W/models/rb_plain1smoke
# BOUNDARY-1's typed smoke shape (src/main/b1/resume_check.py SMOKE_SHAPE): --debug's own rollout target cannot be resumed
DBG=(--debug --rollout-target-samples 4096 --batch-size 256 --n-epochs 1 --checkpoint-every-steps 4000 --device cpu)
FIRST=("${BASE[@]}" "${LEVER[@]}" "${DBG[@]}" --steps 16000 --seed 9301 --run-name rb_plain1smoke)

if ! step first; then
  rm -rf "$RUN"
  low 3000 10 first.log PLAIN1_SMOKE_SIGKILL_AT_UPDATE=3 -- "$PY" "$HERE/smoke_entry.py" "${FIRST[@]}"; rc=$?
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
  low 3000 10 restart.log X=1 -- "$PY" "$HERE/smoke_entry.py" "${CHILD[@]}"; rc=$?
  say "restart: exit $rc"; [ "$rc" = 0 ] || { say "HOLD: the restart did not finish"; exit 4; }
  mark restart
fi
if ! step phase2; then
  low 3000 10 phase2.log X=1 -- "$PY" "$HERE/smoke_entry.py" --model "$RUN/final_model.zip" --run-dir "$RUN" --steps 20000 --device cpu --debug; rc=$?
  say "phase2: exit $rc"; [ "$rc" = 0 ] || { say "HOLD: phase2 did not finish"; exit 4; }
  mark phase2
fi
if ! step play; then
  BANKED=$(ls "$MAIN"/models/rb_b1c_s5101/checkpoints/checkpoint_5000????_steps.zip | head -1)
  "$PY" - "$RUN/final_model.zip" "$BANKED" > "$W/cells_plan.json" <<'EOF'
import json, sys
print(json.dumps([sys.argv[1:]]))
EOF
  low 3000 16 play.log X=1 -- "$PY" -m main.h2h play-many --cells "$W/cells_plan.json" --pairs 4 --batch-pairs 4 --panel forum72 --seed 0 \
      --device cpu --purpose audit --label plain1_smoke --oracle-reveal-mode off --threads 1 --torch-threads 1 --out "$W/ledger"; rc=$?
  say "play: exit $rc"; [ "$rc" = 0 ] || { say "HOLD: play failed"; exit 4; }
  mark play
fi
say "SMOKE COMPLETE"
