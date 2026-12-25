#!/usr/bin/env bash
# GROW-1's CPU smoke (DRAFT registration §9): a student distilled from a nominated final for 16,000 steps, through all
# three phases, with the real trainer under --debug in a SCRATCH models directory, never models/. RESUMABLE by markers
# in $W/done.
#   teacher   THE TEACHER FILE: a nominated final (rb_x74_swapdose_s7371, read-only; $GROW1_TEACHER overrides), hashed.
#             (A teacher trained here for 8,192 steps was tried first: after two updates its policy is still uniform
#             to 1e-6 nats, so "the KL falls" read nothing. A real teacher starts the student at about 1.5 nats.)
#   distill   stage A: a FRESH student of ANOTHER architecture (PLAIN-1's registered arm: 256 wide, the plain token
#             set) with --online-teacher and the semantics consent, to 16,000 steps, a checkpoint every 4,000,
#             SIGKILLed at its 3rd update
#   restart   the launcher's own resume child from the checkpoint its code names, to 16,000 (stage A's final)
#   reads     main.online_teacher status / handover on stage A; agree on one held-out panel (2 games)
#   anchor    stage B: a FORK of stage A's final WITHOUT the teacher flag, --magnet-kl-coef 1 --magnet-anneal-steps
#             14000, to 36,000; the leak guard's stop is injected after its 2nd update (a COMMITTED crash save)
#   crashres  the launcher's resume child from that crash save: the anchor's weight continues from saved state and
#             the anneal ends in this process (weight 0 folded), to 36,000 (stage B's final)
#   plain     an extension of stage B (--steps 40,000) from its final: it STARTS past the anneal, so no anchor slot
#   play      main.h2h: stage B's final against the teacher, 4 pairs, one engine on the CPU. PROVES THE PATH (legal
#             games end to end); its scores are never read
#   extend    stage A again: the same run extended to 28,000 steps from its final, typing no lever flag (the
#             registration's "one more leg"); the teacher's flags are restored from the run's record
# It writes exit codes to $W/smoke.status; smoke_check.py reads the records.
set -u
MAIN=/home/goodlad/dev/gen3ai
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
W=${GROW1_SMOKE_DIR:-/home/goodlad/.cache/gen3ai/grow1_smoke}
CODE=${GROW1_CODE_DIR:-$(cd "$HERE/../../../.." && pwd)}
PY=/home/goodlad/miniconda3/envs/gen3ai_torch28/bin/python3
PLAIN=$HERE/../plain1_2026-12-24/fresh_arm_plain1.json
mkdir -p "$W/models" "$W/logs" "$W/done" "$W/ledger"
say() { printf '%s GROW1SMOKE: %s\n' "$(date '+%F %T')" "$*" >> "$W/smoke.status"; }
CPUS=$(PYTHONPATH=$MAIN/src "$PY" -m utils.core_split agent-cpus) || { say "HOLD: no agent cores"; exit 5; }
mapfile -t LEVER < <("$PY" -c 'import json,sys; print("\n".join(json.load(open(sys.argv[1]))["lever"]))' "$PLAIN")
[ "${#LEVER[@]}" -gt 10 ] || { say "HOLD: no lever tokens"; exit 5; }
BASE=(--arch production --ent-coef 0.0125 --behaviour-check warn)

low() {  # low <max s> <GB> <log> <env...> -- <cmd...>
  local max=$1 gb=$2 log=$3; shift 3; local envs=()
  while [ "$1" != "--" ]; do envs+=("$1"); shift; done; shift
  env CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="$CODE/src" \
      GEN3AI_MODELS_DIR="$W/models" "${envs[@]}" nice -n 19 taskset -c "$CPUS" \
      "$MAIN/scripts/ops/mem_cap.sh" --max-run-s "$max" "$gb" "$@" >> "$W/logs/$log" 2>&1 < /dev/null
}
child_argv() {  # child_argv <run dir> <first argv...>: the argv main's launcher code would restart the run with
  PYTHONPATH=$CODE/src CUDA_VISIBLE_DEVICES="" nice -n 19 taskset -c "$CPUS" "$PY" - "$@" <<'PYEOF'
import sys
from main.launcher.checkpoint import find_latest_checkpoint, resume_child_args
run, args = sys.argv[1], sys.argv[2:]
ckpt = find_latest_checkpoint(run_dir=run)
if ckpt is None:
    sys.exit("no resumable checkpoint")
print("\n".join(resume_child_args(args, ckpt, run)[0]))
PYEOF
}
step() { [ -e "$W/done/$1" ]; }
mark() { date '+%F %T' > "$W/done/$1"; }
cd "$CODE" || exit 5
TEACHER=${GROW1_TEACHER:-$MAIN/models/rb_x74_swapdose_s7371/final_model.zip}
A=$W/models/rb_grow1smoke_a
B=$W/models/rb_grow1smoke_b
# the typed smoke shape (src/main/b1/resume_check.py SMOKE_SHAPE): --debug's own rollout target cannot be resumed
DBG=(--debug --rollout-target-samples 4096 --batch-size 256 --checkpoint-every-steps 4000 --device cpu)

[ -s "$TEACHER" ] || { say "HOLD: no teacher file $TEACHER"; exit 4; }
SHA=$(sha256sum "$TEACHER" | cut -d' ' -f1)
printf '%s\n%s\n' "$TEACHER" "$SHA" > "$W/teacher.txt"
# stage A: no accumulation, two passes (the recipe the registration recommends for a supervised target)
FIRST=("${BASE[@]}" "${LEVER[@]}" "${DBG[@]}" --n-epochs 2 --grad-accum-steps 1 --steps 16000 --seed 9401 --run-name rb_grow1smoke_a
       --online-teacher "$TEACHER" --online-teacher-sha256 "$SHA" --online-teacher-obs-gap accept)
if ! step distill; then
  rm -rf "$A"
  low 3000 10 distill.log GROW1_SMOKE_SIGKILL_AT_UPDATE=3 -- "$PY" "$HERE/smoke_entry.py" "${FIRST[@]}"; rc=$?
  say "distill: exit $rc (a kill is expected); latest.txt -> $(cat "$A/latest.txt" 2>/dev/null)"
  [ "$rc" != 0 ] && [ -s "$A/latest.txt" ] || { say "HOLD: distill left no checkpoint, or was not killed"; exit 4; }
  mark distill
fi
if ! step restart; then
  mapfile -t CHILD < <(child_argv "$A" "${FIRST[@]}")
  [ "${#CHILD[@]}" -gt 0 ] || { say "HOLD: the launcher code names no checkpoint for stage A"; exit 4; }
  printf '%s\n' "${CHILD[@]}" > "$W/logs/restart.childargv.txt"
  low 3000 10 restart.log X=1 -- "$PY" "$HERE/smoke_entry.py" "${CHILD[@]}"; rc=$?
  say "restart: exit $rc"; [ "$rc" = 0 ] || { say "HOLD: the stage-A restart did not finish"; exit 4; }
  mark restart
fi
if ! step reads; then
  low 600 4 reads.log X=1 -- "$PY" -m main.online_teacher status "$A" --window-steps 4096 --min-gain 0.005 --cap-steps 16000; say "status: exit $?"
  low 600 4 reads.log X=1 -- "$PY" -m main.online_teacher handover "$A" --window-steps 8192 --max-excess 0.05; say "handover: exit $?"
  low 1500 8 reads.log X=1 -- "$PY" -m main.online_teacher agree --student "$A/final_model.zip" --teacher "$TEACHER" \
      --teacher-sha256 "$SHA" --obs-gap accept --panels forum72 --battles 2 --seed 0 --out "$W/agree.json"; rc=$?
  say "agree: exit $rc"; [ "$rc" = 0 ] || { say "HOLD: agree failed"; exit 4; }
  mark reads
fi
# stage B: the hand-over. A FORK of stage A's final, NO teacher flag; the PPO shape typed back (one pass, accumulation 4)
SECOND=(--model "$A/final_model.zip" --run-name rb_grow1smoke_b --seed 9402 --steps 36000 --device cpu --debug
        --n-epochs 1 --grad-accum-steps 4 --fork-lr 1e-4 --magnet-kl-coef 1.0 --magnet-anneal-steps 14000
        --allow-empty-pool)   # stage A promoted no snapshot in 16,000 steps: a fork refuses an empty pool unless told
if ! step anchor; then
  rm -rf "$B"
  sha256sum "$A/final_model.zip" > "$W/a_final_at_fork.sha256"   # the extend step replaces this file later
  low 3000 10 anchor.log GROW1_SMOKE_LEAK_AFTER_UPDATE=2 -- "$PY" "$HERE/smoke_entry.py" "${SECOND[@]}"; rc=$?
  say "anchor: exit $rc (6 = the injected leak stop, expected); latest.txt -> $(cat "$B/latest.txt" 2>/dev/null)"
  [ "$rc" = 6 ] && [ "$(cat "$B/latest.txt" 2>/dev/null)" = "final_model_exception.zip" ] || { say "HOLD: stage B left no committed crash save"; exit 4; }
  mark anchor
fi
if ! step crashres; then
  mapfile -t CHILD < <(child_argv "$B" "${SECOND[@]}")
  [ "${#CHILD[@]}" -gt 0 ] || { say "HOLD: the launcher code names no checkpoint for stage B"; exit 4; }
  printf '%s\n' "${CHILD[@]}" > "$W/logs/crashres.childargv.txt"
  low 3000 10 crashres.log X=1 -- "$PY" "$HERE/smoke_entry.py" "${CHILD[@]}"; rc=$?
  say "crashres: exit $rc"; [ "$rc" = 0 ] || { say "HOLD: the stage-B restart from its crash save did not finish"; exit 4; }
  mark crashres
fi
if ! step plain; then
  low 3000 10 plain.log X=1 -- "$PY" "$HERE/smoke_entry.py" --model "$B/final_model.zip" --run-dir "$B" --steps 40000 --device cpu --debug; rc=$?
  say "plain: exit $rc"; [ "$rc" = 0 ] || { say "HOLD: the plain-PPO extension did not finish"; exit 4; }
  mark plain
fi
if ! step play; then
  "$PY" - "$B/final_model.zip" "$TEACHER" > "$W/cells_plan.json" <<'PYEOF'
import json, sys
print(json.dumps([sys.argv[1:]]))
PYEOF
  low 3000 16 play.log X=1 -- "$PY" -m main.h2h play-many --cells "$W/cells_plan.json" --pairs 4 --batch-pairs 4 --panel forum72 --seed 0 \
      --device cpu --purpose audit --label grow1_smoke --oracle-reveal-mode off --threads 1 --torch-threads 1 --out "$W/ledger"; rc=$?
  say "play: exit $rc"; [ "$rc" = 0 ] || { say "HOLD: play failed"; exit 4; }
  mark play
fi
if ! step extend; then
  # "one more leg" of stage A, the registration's remedy when the stop measure still reads CONTINUE: the SAME run
  # extended from its final with NO lever flag typed (the teacher's five flags come back from the run's own record)
  low 3000 10 extend.log X=1 -- "$PY" "$HERE/smoke_entry.py" --model "$A/final_model.zip" --run-dir "$A" --steps 28000 --device cpu --debug; rc=$?
  say "extend: exit $rc"; [ "$rc" = 0 ] || { say "HOLD: the stage-A extension did not finish"; exit 4; }
  mark extend
fi
say "SMOKE COMPLETE"
