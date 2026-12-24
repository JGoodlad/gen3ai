#!/bin/bash
# H2 XCAL, ENGINE 2 (PREREG Amendments 1 and 2): ONE leg (default p72) on the TRAINER cores, only while nothing trains and
# no GPU lease is held.   setsid /home/goodlad/gen3ai_archive/h2_xcal/engine2.sh </dev/null >/dev/null 2>&1 &
# The leg's two plays, as run_legs.sh: pass 1 (play_wide.py, the wide rows), then `drive` (the rest and the ONE read).
# It REFUSES to start under a lease or a live run, and ends at a cell boundary when it is moved off the trainer cores,
# when a training run goes live, when a lease is taken, or when $OUT/engine2.stop exists. The leg is then resumed by
# engine 1 (run_legs.sh) or by this file again. NEVER start it after a reboot: then run_legs.sh alone is the whole run.
# The two engines never share a leg (leglock_<leg>); the ledger's claim also refuses a cell twice.
set -u
# E2_OUT / E2_ROOT / E2_REH: the rehearsal of the stop path alone; a counted start sets none of them.
A=/home/goodlad/gen3ai_archive/h2_xcal; OUT=${E2_OUT:-$A}; ROOT=${E2_ROOT:-$A/_ledger}; REH=${E2_REH:-None}
CODE=/home/goodlad/dev/gen3ai-worktrees/h2-cpu; REG=$CODE/designs/research_state/measurements/h2_xcal_2026-12-21
LEG=${1:-p72}; PIN=/home/goodlad/dev/gen3ai-reads/x72_kakuna_15136b61
export CUDA_VISIBLE_DEVICES="" PYTHONPATH=$CODE/src GEN3AI_PYTHON=/home/goodlad/miniconda3/envs/gen3ai_torch28/bin/python3
unset GEN3AI_TEST_ALLOW_GPU GEN3AI_GPU_LEASE_TOKEN
say() { echo "$(date '+%F %T') engine2 $*" >> "$OUT/status"; }
cd $CODE || exit 2; mkdir -p "$OUT"
[ -f "$REG/play_wide.py" ] || exit 2
exec 8>"$OUT/lock2"; flock -n 8 || { say "REFUSED: a second engine holds the lock"; exit 3; }
exec 7>>"$OUT/leglock_$LEG"; flock -n 7 || { say "REFUSED: $LEG is held by another engine or a surviving play"; exit 3; }
[ -f "$OUT/leg_$LEG/read.json" ] && { say "$LEG already counted"; exit 0; }
TC=$($GEN3AI_PYTHON -m utils.core_split trainer-cpus) || exit 2
live() { $GEN3AI_PYTHON -m utils.core_split show | grep -q 'no training launcher or trainer is live'; }
leased() { scripts/ops/gpu_lease.sh status 2>&1 | grep -q '^LEASED'; }
live || { say "REFUSED: a training run is live"; exit 3; }
leased && { say "REFUSED: a GPU lease is held"; exit 3; }
[ "$(git -C $PIN rev-parse HEAD)" = 15136b61634b667bb9da5ccc6647ff9265238829 ] && [ -z "$(git -C $PIN status --porcelain)" ] \
    || { say "REFUSED: the pin checkout is not clean at 15136b61"; exit 3; }
rm -f "$OUT/engine2.stop"
say "START $LEG pid $$ on $TC code $(git rev-parse --short HEAD)"
export OUT ROOT REH LEG PIN REG TC
nice -n 19 taskset -c "$TC" bash -c '
say() { echo "$(date "+%F %T") engine2 $*" >> "$OUT/status"; }
RP=""; [ "$REH" = None ] || RP="--rehearsal-pairs $REH"
say "$LEG pass 1 starts"
"$GEN3AI_PYTHON" "$REG/play_wide.py" --leg "$LEG" --work-dir "$OUT/pass1_$LEG" --ledger-root "$ROOT" --cpus "$TC" $RP >> "$OUT/pass1_$LEG.out" 2>&1
e=$?; say "$LEG pass 1 exit $e"; [ $e = 0 ] || exit $e
[ -e "$OUT/engine2.stopping" ] && { say "$LEG drive not started: a stop is pending"; exit 4; }
say "$LEG drive starts"
exec "$GEN3AI_PYTHON" -c "
import sys; from pathlib import Path; from main.refcal import cross as C
sys.exit(C.drive(\"$LEG\", Path(\"$PIN\"), Path(\"$OUT/leg_$LEG\"), \"cpu\", ledger_root=Path(\"$ROOT\"), registration=\"h2_xcal\", rehearsal_pairs=$REH, cpus=\"$TC\"))" >> "$OUT/leg_$LEG.out" 2>&1
' 8>&- &
D=$!
rm -f "$OUT/engine2.stopping"
cells() { cat "$OUT/pass1_$LEG/run.log" "$OUT/leg_$LEG/run.log" 2>/dev/null | grep -c '^\[h2h\] batch '; }
kids() { ps -o pid= --ppid "$1" 2>/dev/null | tr -d ' '; }
play_pid() {   # the play under the driver now running: the mem_cap wrapper the python driver started
    local p; for p in $D $(kids $D); do local c; for c in $(kids $p); do
        grep -qa 'play-many' /proc/$c/cmdline 2>/dev/null && { echo $c; return; }; done; done; }
why=""; at=0
while [ -d /proc/$D ] && [ "$(awk '{print $3}' /proc/$D/stat 2>/dev/null)" != Z ]; do
    sleep 10
    if [ -z "$why" ]; then
        now=$(taskset -cp $D 2>/dev/null | sed 's/.*: //')
        if [ -n "$now" ] && [ "$now" != "$TC" ]; then why="moved to $now"
        elif [ -e "$OUT/engine2.stop" ]; then why="stop file"
        elif ! live; then why="a training run is live"
        elif leased; then why="a GPU lease is held"; fi
        [ -n "$why" ] && { at=$(cells); : > "$OUT/engine2.stopping"; say "will stop at the next cell boundary: $why"; }
    elif [ "$(cells)" != "$at" ]; then
        C=$(play_pid); say "cell boundary: SIGTERM to its play ${C:-none}"; [ -n "$C" ] && kill -TERM "$C"; break
    fi
done
wait $D; e=$?; rm -f "$OUT/engine2.stopping"; say "$LEG engine exit $e"; exit $e
