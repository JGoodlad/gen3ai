#!/usr/bin/env bash
# COOL: legs of the gate cross in the order given (PREREG section 7), one at a time; stops at the first non-zero
# exit. Each leg's output goes to its own file (it prints a grand mean at its end: read blind). H1's script with
# the registration fixed to cool:  gate_legs.sh <lease token file> <leg> [<leg> ...]
set -u
MAIN=/home/goodlad/dev/gen3ai
PY=/home/goodlad/miniconda3/envs/gen3ai_torch28/bin/python3
P=/home/goodlad/dev/gen3ai-reads/x72_kakuna_15136b61
W=/home/goodlad/gen3ai_archive/cool
TOKF=${1:?usage: gate_legs.sh <lease token file> <leg> [<leg> ...]}; shift
cd "$MAIN" || exit 1
export PYTHONPATH="$MAIN/src" GEN3AI_GPU_LEASE_TOKEN_FILE="$TOKF"; unset CUDA_VISIBLE_DEVICES GEN3AI_MODELS_DIR
for leg in "$@"; do
  printf '%s COOLX: START cool leg %s\n' "$(date '+%F %T')" "$leg" >> "$W/gate.status"
  T0=$(date +%s)
  "$PY" -m main.refcal.cross drive --registration cool --leg "$leg" --pin-dir "$P" --work-dir "$W/leg_$leg" \
      --ledger-root "$W/_ledger" --device cuda > "$W/leg_$leg.out" 2>&1 < /dev/null
  rc=$?
  printf '%s COOLX: END cool leg %s: drive exit %s after %s s\n' "$(date '+%F %T')" "$leg" "$rc" "$(( $(date +%s) - T0 ))" >> "$W/gate.status"
  [ "$rc" = 0 ] || { printf '%s COOLX: HOLD: cool leg %s exited %s\n' "$(date '+%F %T')" "$leg" "$rc" >> "$W/gate.status"; exit 1; }
done
printf '%s COOLX: LEGS COMPLETE: cool %s\n' "$(date '+%F %T')" "$*" >> "$W/gate.status"
