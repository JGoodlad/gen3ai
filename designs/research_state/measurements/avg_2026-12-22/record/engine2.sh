#!/bin/bash
# AVG's SECOND engine: the leg p72 on the trainer cores, while nothing trains and no GPU lease is held (orchestrator, 2026-12-21).
#   setsid /home/goodlad/gen3ai_archive/avg_2026-12-22/engine2.sh </dev/null >/dev/null 2>&1 &
# Disjoint from engine 1 by leg (engine 1 plays forum72, then heldout72_hpfix). Same ledger root: a cell another live engine
# holds is refused by the ledger's claim, never played twice. It stops itself at a cell boundary when the pin enforcer has
# moved it off the trainer cores (a lease is held), when a training run is live, or when $OUT/engine2.stop exists.
# NEVER start it after a reboot: then one engine on the agent cores (run_legs.sh) is the whole run.
set -u
# E2_OUT / E2_ROOT / E2_REG / E2_REH: the rehearsal of the stop path alone; a counted start sets none of them.
A=/home/goodlad/gen3ai_archive/avg_2026-12-22; OUT=${E2_OUT:-$A/legs}; ROOT=${E2_ROOT:-$A/_ledger}; REG=${E2_REG:-avg3}; REH=${E2_REH:-None}; W=/home/goodlad/dev/gen3ai-worktrees/avg; LEG=${1:-p72}
export CUDA_VISIBLE_DEVICES="" PYTHONPATH=$W/src GEN3AI_PYTHON=/home/goodlad/miniconda3/envs/gen3ai_torch28/bin/python3
say() { echo "$(date '+%F %T') engine2 $*" >> "$OUT/status"; }
cd $W || exit 2
exec 8>"$OUT/lock2"; flock -n 8 || { say "REFUSED: a second engine holds the lock"; exit 3; }
TC=$($GEN3AI_PYTHON -m utils.core_split trainer-cpus) || exit 2
live() { $GEN3AI_PYTHON -m utils.core_split show | grep -q 'no training launcher or trainer is live'; }
live || { say "REFUSED: a training run is live"; exit 3; }
if scripts/ops/gpu_lease.sh status 2>&1 | grep -q '^LEASED'; then say "REFUSED: a GPU lease is held"; exit 3; fi
rm -f "$OUT/engine2.stop"; mkdir -p "$OUT/$LEG"
say "START $LEG pid $$ on $TC"
nice -n 19 taskset -c "$TC" "$GEN3AI_PYTHON" -c "
import sys; from pathlib import Path; from main.refcal import cross as C
sys.exit(C.drive('$LEG', Path('/home/goodlad/dev/gen3ai-reads/x72_kakuna_15136b61'), Path('$OUT/$LEG'), 'cpu', ledger_root=Path('$ROOT'), registration='$REG', rehearsal_pairs=$REH, cpus='$TC'))" >> "$OUT/$LEG.out" 2>&1 8>&- &
D=$!
cells() { grep -c '^\[h2h\] batch ' "$OUT/$LEG/run.log" 2>/dev/null; }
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
wait $D; say "$LEG drive exit $?"
