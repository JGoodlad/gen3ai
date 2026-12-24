#!/bin/bash
# H2 XCAL, ENGINE 1 (PREREG Amendments 1 and 2): counted legs on the CPU, on the agent cores, one at a time, resumable. DETACHED:
#   setsid /home/goodlad/gen3ai_archive/h2_xcal/run_legs.sh </dev/null >/dev/null 2>&1 &
# Legs: the arguments, default "heldout72_hpfix p72". forum72 ONLY on the orchestrator's word (then: run_legs.sh forum72).
# A leg is TWO plays into its one request (Amendment 2: the pin serves two architectures an engine, a leg holds three):
#   pass 1  play_wide.py: the wide rows x the references            (work dir pass1_<leg>)
#   pass 2  main.refcal.cross drive: the rest, then the leg's ONE read (work dir leg_<leg>); only after pass 1 exits 0
# The tool's CPU venue: nice 19, the agent cores (utils.core_split), mem_cap.sh 24, three threads, inside the CPU lane.
# A counted leg (its read.json exists) is skipped; a recorded cell is never replayed; a leg another engine holds
# (leglock_<leg>) is not started. Nothing here prints a score: output goes to *.out files that stay UNREAD until decide.
# E1_OUT / E1_ROOT / E1_REH: a rehearsal of this path alone; a counted start sets none of them.
set -u
A=/home/goodlad/gen3ai_archive/h2_xcal; W=${E1_OUT:-$A}; ROOT=${E1_ROOT:-$A/_ledger}; REH=${E1_REH:-}
CODE=/home/goodlad/dev/gen3ai-worktrees/h2-cpu; REG=$CODE/designs/research_state/measurements/h2_xcal_2026-12-21
PIN=/home/goodlad/dev/gen3ai-reads/x72_kakuna_15136b61
export CUDA_VISIBLE_DEVICES="" PYTHONPATH=$CODE/src GEN3AI_PYTHON=/home/goodlad/miniconda3/envs/gen3ai_torch28/bin/python3
unset GEN3AI_TEST_ALLOW_GPU GEN3AI_GPU_LEASE_TOKEN
[ -f "$CODE/src/utils/cpu_lane.py" ] && [ -f "$REG/play_wide.py" ] || exit 2
cd "$CODE" || exit 2; mkdir -p "$W"
say() { echo "$(date '+%F %T') engine1 $*" >> "$W/status"; }
exec 9>"$W/lock1"; flock -n 9 || { say "REFUSED: another engine 1 holds the lock"; exit 3; }
[ "$(git -C $PIN rev-parse HEAD)" = 15136b61634b667bb9da5ccc6647ff9265238829 ] && [ -z "$(git -C $PIN status --porcelain)" ] \
    || { say "REFUSED: the pin checkout is not clean at 15136b61"; exit 3; }
LEGS=${*:-heldout72_hpfix p72}
say "START pid $$ code $(git rev-parse --short HEAD) legs: $LEGS${REH:+ REHEARSAL at $REH pairs}"
rc=0
for leg in $LEGS; do
    if [ -f "$W/leg_$leg/read.json" ]; then say "$leg already counted"; continue; fi
    exec 7>>"$W/leglock_$leg"   # held by whichever engine drives the leg, and by its plays while they live
    if ! flock -n 7; then exec 7>&-; say "$leg is held by another engine or a surviving play: not started"; rc=1; continue; fi
    say "$leg pass 1 starts"
    "$GEN3AI_PYTHON" "$REG/play_wide.py" --leg "$leg" --work-dir "$W/pass1_$leg" --ledger-root "$ROOT" \
        ${REH:+--rehearsal-pairs $REH} >> "$W/pass1_$leg.out" 2>&1 9>&-
    e=$?; say "$leg pass 1 exit $e"
    if [ $e = 0 ]; then
        say "$leg drive starts"
        "$GEN3AI_PYTHON" -m main.refcal.cross drive --registration h2_xcal --leg "$leg" --pin-dir "$PIN" \
            --work-dir "$W/leg_$leg" --ledger-root "$ROOT" --device cpu ${REH:+--rehearsal-pairs $REH} >> "$W/leg_$leg.out" 2>&1 9>&-
        e=$?; say "$leg drive exit $e"
    fi
    exec 7>&-
    [ $e = 0 ] || { rc=$e; break; }
done
say "END exit $rc; counted legs: $(ls $W/leg_*/read.json 2>/dev/null | wc -l)"
exit $rc
