#!/usr/bin/env bash
# G3 SIXES: the launch driver (PREREG §5). A frozen record of how the three forks were launched; ONE instance.
#
#   launch_driver.sh <lease token file>      from a nice-0 shell, detached (setsid nohup), the card visible
#
# The three forks, one at a time in lineage order (X76's rounds ran the same way). For each: skip a fork that already
# holds its final at the target; the launcher's own dry run must exit 0 and print the registered role, pin and recipe
# lines; the launch runs in the foreground of this driver on the trainer cores, never under a timeout; a launch that
# does not end with exit 0 and a final at the target is a HOLD and nothing further is launched. The driver changes
# no flag, deletes nothing and never relaunches by itself (the launcher's own crash restarts are the launcher's).
# Every line goes to $W/driver.status; each launch's output to $W/launch_s738N.launcher.log.
set -u
TOKF=${1:?usage: launch_driver.sh <lease token file>}
MAIN=/home/goodlad/dev/gen3ai
PY=/home/goodlad/miniconda3/envs/gen3ai_torch28/bin/python3
REG=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
W=/home/goodlad/gen3ai_archive/g3_sixes
PIN=3b5f47b7976f497ecd55688acf415cae66570c78
TARGET=480000170
HARD_STOP_S=68400            # 19.0 GPU-h of launcher wall over the three forks: no further fork starts past it
mkdir -p "$W"
say() { printf '%s G3W: %s\n' "$(date '+%F %T')" "$*" >> "$W/driver.status"; }
hold() { say "HOLD: $*"; exit 1; }
step_of() { "$PY" -c 'import json,sys; print(int(json.load(open(sys.argv[1]))["num_timesteps"]))' "$1/metadata.json" 2>/dev/null || echo 0; }

[ "$(nice)" = 0 ] || hold "this driver runs at nice $(nice); a launch needs nice 0"
[ -s "$TOKF" ] || hold "no lease token file at $TOKF"
[ "$(git -C "$MAIN" rev-parse "$PIN^{commit}" 2>/dev/null)" = "$PIN" ] || hold "the pin $PIN is not in the repository"
TC=$(cd "$MAIN" && PYTHONPATH="$MAIN/src" "$PY" -m utils.core_split trainer-cpus) || hold "no trainer cores"
say "ARMED: pin ${PIN:0:8}, trainer cores $TC, registration $REG"
USED=0
for N in 1 2 3; do
  RUN="$MAIN/models/rb_g3_sixes_s738$N"
  A=$(cat "$REG/argv_g3_s738$N.txt") || hold "no argv file for lineage $N"
  if [ -f "$RUN/final_model.zip" ] && [ "$(step_of "$RUN")" -ge "$TARGET" ]; then say "SKIP s738$N: its final is at step $(step_of "$RUN")"; continue; fi
  [ -e "$RUN" ] && hold "s738$N: $RUN exists without a final at the target (a crash resume is the orchestrator's ruling, never this driver's)"
  [ "$USED" -lt "$HARD_STOP_S" ] || hold "s738$N: $USED s of launcher wall are spent, past the hard stop of $HARD_STOP_S s"
  case "$(cd "$MAIN" && scripts/ops/gpu_lease.sh status 2>&1 | head -1)" in "LEASED: lease owner 'g3-sixes',"*) ;; *) hold "s738$N: the GPU lease is not g3-sixes'";; esac
  D="$W/launch_s738$N.dryrun.txt"
  ( cd "$MAIN" && env -u CUDA_VISIBLE_DEVICES -u GEN3AI_MODELS_DIR GEN3AI_GPU_LEASE_TOKEN_FILE="$TOKF" PYTHONPATH="$MAIN/src" "$PY" -m main.launcher --dry-run $A ) > "$D" 2>&1
  drc=$?
  [ "$drc" = 0 ] || hold "s738$N: the dry run exited $drc (see $D)"
  for want in "role        : FORK of $MAIN/models/rb_x74_swapdose_s737$N" "pin         : $PIN  (source: pin_commit)" \
              "ent_coef                 0.0 " "magnet_kl_coef           0.05 " "trunk_precision          'fp32'     (TYPED)"; do
    grep -qF -- "$want" "$D" || hold "s738$N: the dry run does not print '$want' (see $D)"
  done
  T0=$(date +%s)
  say "START s738$N: python -m main.launcher $A"
  ( cd "$MAIN" && export PYTHONPATH="$MAIN/src" GEN3AI_GPU_LEASE_TOKEN_FILE="$TOKF"; unset CUDA_VISIBLE_DEVICES GEN3AI_MODELS_DIR
    exec taskset -c "$TC" "$PY" -m main.launcher $A ) > "$W/launch_s738$N.launcher.log" 2>&1 < /dev/null
  rc=$?
  T1=$(date +%s); USED=$((USED + T1 - T0))
  say "END s738$N: launcher exit $rc after $((T1 - T0)) s (cumulative $USED s); recorded step $(step_of "$RUN")"
  [ "$rc" = 0 ] || hold "s738$N: the launcher exited $rc"
  [ -f "$RUN/final_model.zip" ] && [ "$(step_of "$RUN")" -ge "$TARGET" ] || hold "s738$N: no final at the target"
done
say "G3 LAUNCHES COMPLETE: three forks ended at the target, $USED s of launcher wall"
