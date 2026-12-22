#!/bin/bash
# AVG's second engine, part two: started once with engine2.sh's pid; same guards, same stop rules (see engine2.sh)
set -u
# E2_OUT / E2_ROOT / E2_REG / E2_REH: the rehearsal of the stop path alone; a counted start sets none of them.
A=/home/goodlad/gen3ai_archive/avg_2026-12-22; OUT=${E2_OUT:-$A/legs}; ROOT=${E2_ROOT:-$A/_ledger}; REG=${E2_REG:-avg3}; REH=${E2_REH:-None}; W=/home/goodlad/dev/gen3ai-worktrees/avg; LEG=heldout72_hpfix; T=heldout72_hpfix_tail
export CUDA_VISIBLE_DEVICES="" PYTHONPATH=$W/src GEN3AI_PYTHON=/home/goodlad/miniconda3/envs/gen3ai_torch28/bin/python3
say() { echo "$(date '+%F %T') engine2 $*" >> "$OUT/status"; }
cd $W || exit 2
while [ -d /proc/${1:?engine2 pid} ]; do sleep 5; done
[ -f "$OUT/p72/read.json" ] || { say "tail NOT started: p72 is not counted"; exit 3; }
exec 8>"$OUT/lock2"; flock -n 8 || { say "REFUSED: a second engine holds the lock"; exit 3; }
TC=$($GEN3AI_PYTHON -m utils.core_split trainer-cpus) || exit 2
live() { $GEN3AI_PYTHON -m utils.core_split show | grep -q 'no training launcher or trainer is live'; }
live || { say "REFUSED: a training run is live"; exit 3; }
if scripts/ops/gpu_lease.sh status 2>&1 | grep -q '^LEASED'; then say "REFUSED: a GPU lease is held"; exit 3; fi
rm -f "$OUT/engine2.stop"; mkdir -p "$OUT/$T"
# n: this engine must finish its cells before engine 1 (forum72, then heldout72_hpfix from its first cell) reaches them
f=$(grep -c '^\[h2h\] batch ' "$OUT/forum72/run.log"); h=$(grep -c '^\[h2h\] batch ' "$OUT/heldout72_hpfix/run.log" 2>/dev/null); h=${h:-0}
n=$(( ((84 - f - h) * 80) / 155 - 3 )); [ "$n" -gt 0 ] || { say "tail NOT started: nothing to take"; exit 0; }
say "START $T pid $$ on $TC: the last $n cells of $LEG, last first (engine 1 has $f + $h of 84)"
nice -n 19 taskset -c "$TC" "$GEN3AI_PYTHON" $A/engine2_tail.py avg3 $LEG $n "$OUT/$T" "$ROOT" "$TC" >> "$OUT/$T.out" 2>&1 8>&- &
D=$!
cells() { grep -c '^\[h2h\] batch ' "$OUT/$T/run.log" 2>/dev/null; }
want=$TC
why=""; at=0
while [ -d /proc/$D ] && [ "$(awk '{print $3}' /proc/$D/stat 2>/dev/null)" != Z ]; do
    sleep 10
    if [ -z "$why" ]; then
        now=$(taskset -cp $D 2>/dev/null | sed 's/.*: //')
        if [ -n "$now" ] && [ "$now" != "$want" ]; then why="moved to $now"
        elif [ -e "$OUT/engine2.stop" ]; then why="stop file"
        elif ! live; then why="a training run is live"; fi
        [ -n "$why" ] && { at=$(cells); say "will stop at the next cell boundary: $why"; }
    elif [ "$(cells)" != "$at" ]; then
        C=$(ps -o pid= --ppid $D | tr -d ' ' | head -1); say "cell boundary: SIGTERM to its play $C"; [ -n "$C" ] && kill -TERM "$C"; break
    fi
done
wait $D; say "$T exit $?"
