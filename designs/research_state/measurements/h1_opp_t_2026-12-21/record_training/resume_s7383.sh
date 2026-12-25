#!/usr/bin/env bash
# H1 OPP-T: the ONE approved resume of fork 3 (PREREG Amendment 3), the launch driver's own launch block with the
# resume argv. Never under a timeout; nice 0; the trainer cores; every child start's argv recorded from /proc.
set -u
MAIN=/home/goodlad/dev/gen3ai; PY=/home/goodlad/miniconda3/envs/gen3ai_torch28/bin/python3
W=/home/goodlad/gen3ai_archive/h1_opp_t; RUN=$MAIN/models/rb_h1_oppt_s7383; TOKF=$HOME/.cache/gen3ai/h1_opp_t/lease.token
L=$W/launch_s7383_resume.launcher.log; OUT=$W/launch_s7383_resume.childargv.txt
say() { printf '%s H1W: %s\n' "$(date '+%F %T')" "$*" >> "$W/driver.status"; }
[ "$(nice)" = 0 ] || { say "HOLD: resume s7383: nice $(nice)"; exit 1; }
[ ! -e "$RUN/final_model.zip" ] && [ ! -e "$L" ] || { say "HOLD: resume s7383: a final or an earlier resume log exists"; exit 1; }
A=$(cat "$W/argv_h1_s7383_resume.txt")
TC=$(cd "$MAIN" && PYTHONPATH="$MAIN/src" "$PY" -m utils.core_split trainer-cpus) || { say "HOLD: no trainer cores"; exit 1; }
T0=$(date +%s); say "RESUME s7383 on cores $TC: python -m main.launcher $A"
( cd "$MAIN" && export PYTHONPATH="$MAIN/src" GEN3AI_GPU_LEASE_TOKEN_FILE="$TOKF"; unset CUDA_VISIBLE_DEVICES GEN3AI_MODELS_DIR
  exec taskset -c "$TC" "$PY" -m main.launcher $A ) > "$L" 2>&1 < /dev/null &
LP=$!; echo "$LP" > "$W/resume_s7383.launcher.pid"; seen=" "
while [ -d "/proc/$LP" ] && [ "$(cut -d' ' -f3 "/proc/$LP/stat" 2>/dev/null)" != Z ]; do
  for pid in $(sed -n 's/.*Child PID \([0-9][0-9]*\) started.*/\1/p' "$L" 2>/dev/null); do
    case "$seen" in *" $pid "*) continue;; esac
    seen="$seen$pid "; argv=$(tr '\0' ' ' < "/proc/$pid/cmdline" 2>/dev/null)
    [ -n "$argv" ] || argv="UNCAPTURED the child was gone before its argv was read"
    printf '%s child %s: %s\n' "$(date '+%F %T')" "$pid" "$argv" >> "$OUT"
  done
  sleep 5
done
wait "$LP"; rc=$?; S=$(( $(date +%s) - T0 ))
say "END resume s7383: launcher exit $rc after $S s (cumulative $((56380 + S)) s); recorded step $("$PY" -c 'import json,sys; print(json.load(open(sys.argv[1]))["num_timesteps"])' "$RUN/metadata.json"); final $([ -f "$RUN/final_model.zip" ] && echo present || echo ABSENT)"
exit $rc
