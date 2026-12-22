#!/usr/bin/env bash
# COOL's CPU smoke of the cosine at the swap's pin (PREREG §5.2 G9; Amendment 0). RESUMABLE: every step leaves a
# marker under $W/done/ and is skipped when its marker exists, so the same command continues after a reboot.
#
#   smoke_driver.sh            # run every step that has no marker, in order; exit 0 when all are done
#
# It trains ONLY in the scratch models directory $W/models (never models/), on the CPU, through main's
# mem_cap.sh (a CPU lane), at nice 19 on the agent cores. Every process is the pin's own trainer, started through
# smoke_entry.py with the src of a checkout of the pin first on PYTHONPATH. No log text of a run is printed by this
# script: it writes exit codes and file names to $W/smoke.status. smoke_check.py reads the records.
#
# THE RUNS (one debug env set, about 2,048 steps an update, checkpoints every 4,000 steps):
#   parent   a FRESH run to 8,000 steps under the KL controller (its final's optimizer holds the rate the cosine starts from)
#   ctl      the parent + 50,000 steps, nothing typed: the control (the KL controller)
#   cos      the parent + 50,000 steps under --anneal-lr-start-steps 8000 --anneal-min-lr 1e-6, uninterrupted
#   kill     the same, SIGKILLed at its 13th update (mid-decay), then restarted ONCE in the launcher's resume role from
#            the checkpoint main's launcher code names (latest.txt -> the last periodic checkpoint)
#   crash    the same, an exception raised inside learn() at its 13th update, then restarted ONCE the same way (at this
#            pin latest.txt -> final_model_exception.zip): the VOID case, on a real process
#   ctl2, cos2   ctl and cos again to 16,000 steps, each with --trunk-precision fp32 typed and an absolute --run-dir,
#            as a launcher's child argv carries them: the two records the config guard is run on
set -u
MAIN=/home/goodlad/dev/gen3ai
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
W=${COOL_SMOKE_DIR:-/home/goodlad/.cache/gen3ai/cool_smoke}
PIN=$W/pin_9e97cad5
PIN_SHA=9e97cad5709da21a1f9d4d8846096c87eb17b1d0
PY=/home/goodlad/miniconda3/envs/gen3ai_torch28/bin/python3
START=8000; TARGET=58000; FLOOR=1e-6; CKPT=4000; AT=13
mkdir -p "$W/models" "$W/logs" "$W/done"
say() { printf '%s COOLSMOKE: %s\n' "$(date '+%F %T')" "$*" >> "$W/smoke.status"; }

[ "$(git -C "$PIN" rev-parse HEAD)" = "$PIN_SHA" ] || { say "HOLD: $PIN is not at the pin"; exit 5; }
[ -z "$(git -C "$PIN" status --porcelain --untracked-files=no)" ] || { say "HOLD: $PIN has modified tracked files"; exit 5; }
CPUS=$(PYTHONPATH=$MAIN/src "$PY" -m utils.core_split agent-cpus) || { say "HOLD: no agent cores"; exit 5; }

# train <name> <max seconds> <env assignments...> -- <trainer args...>: one training process, to its end
train() {
  local name=$1 max=$2; shift 2
  local envs=()
  while [ "$1" != "--" ]; do envs+=("$1"); shift; done; shift
  say "START $name: $*"
  env CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="$PIN/src" \
      GEN3AI_MODELS_DIR="$W/models" COOL_SMOKE_ARGV_RECORD="$W/logs/$name.childargv.txt" "${envs[@]}" \
      nice -n 19 taskset -c "$CPUS" "$MAIN/scripts/ops/mem_cap.sh" --max-run-s "$max" 8 \
      "$PY" "$HERE/smoke_entry.py" "$@" >> "$W/logs/$name.log" 2>&1 < /dev/null
  local rc=$?
  say "END $name: exit $rc"
  return $rc
}

# restart_args <run dir> <original trainer args...>: the launcher's own resume-role argv for that run, one token a line
restart_args() {
  local run=$1; shift
  PYTHONPATH=$MAIN/src CUDA_VISIBLE_DEVICES="" "$MAIN/scripts/ops/cpu_lane.sh" "$PY" - "$run" "$@" <<'EOF'
import sys
from main.launcher.checkpoint import find_latest_checkpoint, resume_child_args
run, args = sys.argv[1], sys.argv[2:]
ckpt = find_latest_checkpoint(run_dir=run)
if ckpt is None:
    sys.exit("no resumable checkpoint")
child, _removed = resume_child_args(args, ckpt, run)
print("\n".join(child))
EOF
}

step() { [ -e "$W/done/$1" ]; }
mark() { date '+%F %T' > "$W/done/$1"; }

cd "$PIN" || exit 5
PARENT=$W/models/rb_coolsmoke_parent
COMMON=(--debug --steps "$TARGET" --checkpoint-every-steps "$CKPT" --seed 9002)
COS=(--anneal-lr-start-steps "$START" --anneal-min-lr "$FLOOR")

if ! step parent; then
  train parent 900 -- --debug --steps "$START" --run-name rb_coolsmoke_parent --checkpoint-every-steps "$CKPT" --seed 9001 \
    || { say "HOLD: the parent did not finish"; exit 4; }
  mark parent
fi
FORK=(--model "$PARENT/final_model.zip" "${COMMON[@]}")

if ! step ctl; then
  rm -rf "$W/models/rb_coolsmoke_ctl"
  train ctl 2400 -- "${FORK[@]}" --run-name rb_coolsmoke_ctl || { say "HOLD: ctl did not finish"; exit 4; }
  mark ctl
fi
if ! step cos; then
  rm -rf "$W/models/rb_coolsmoke_cos"
  train cos 2400 -- "${FORK[@]}" --run-name rb_coolsmoke_cos "${COS[@]}" || { say "HOLD: cos did not finish"; exit 4; }
  mark cos
fi
for kind in kill crash; do
  run=$W/models/rb_coolsmoke_$kind
  args=("${FORK[@]}" --run-name "rb_coolsmoke_$kind" "${COS[@]}")
  if ! step "${kind}_first"; then
    rm -rf "$run" "$W/logs/$kind.childargv.txt" "$W/logs/$kind.log" "$W/done/${kind}_restart"
    if [ "$kind" = kill ]; then var=COOL_SMOKE_SIGKILL_AT_UPDATE; else var=COOL_SMOKE_RAISE_AT_UPDATE; fi
    train "$kind" 2400 "$var=$AT" -- "${args[@]}"
    rc=$?
    [ "$rc" != 0 ] || { say "HOLD: $kind ended with exit 0, the injected death did not happen"; exit 4; }
    say "$kind: the first process died with exit $rc; latest.txt -> $(cat "$run/latest.txt" 2>/dev/null)"
    ls -la --time-style=long-iso "$run" "$run/checkpoints" > "$W/logs/$kind.files_after_death.txt" 2>&1
    cp "$run/metadata.json" "$W/logs/$kind.metadata_after_death.json" 2>/dev/null
    mark "${kind}_first"
  fi
  if ! step "${kind}_restart"; then
    mapfile -t child < <(restart_args "$run" "${args[@]}")
    [ "${#child[@]}" -gt 0 ] || { say "HOLD: $kind: main's launcher code names no checkpoint to resume"; exit 4; }
    say "$kind: RESTART in the resume role: ${child[*]}"
    train "$kind" 2400 -- "${child[@]}" || { say "HOLD: the restart of $kind did not finish"; exit 4; }
    mark "${kind}_restart"
  fi
done
# ctl2 / cos2: the same pair to 16,000 steps with an argv of the LAUNCHER's shape (a recipe flag typed on both sides,
# as the launcher's restored knobs are, and an absolute --run-dir): the records the config guard is registered on
for pair in ctl2 cos2; do
  if ! step "$pair"; then
    run=$W/models/rb_coolsmoke_$pair
    rm -rf "$run" "$W/logs/$pair.log" "$W/logs/$pair.childargv.txt"
    extra=(); [ "$pair" = cos2 ] && extra=("${COS[@]}")
    train "$pair" 1200 -- --model "$PARENT/final_model.zip" --debug --steps 16000 --checkpoint-every-steps "$CKPT" --seed 9002 \
        --trunk-precision fp32 --run-name "rb_coolsmoke_$pair" --run-dir "$run" "${extra[@]}" \
      || { say "HOLD: $pair did not finish"; exit 4; }
    mark "$pair"
  fi
done
say "SMOKE RUNS COMPLETE"
exit 0
