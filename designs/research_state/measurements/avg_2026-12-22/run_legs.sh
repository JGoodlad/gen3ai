#!/bin/bash
# AVG: the three counted legs, on the CPU, resumable. Run it DETACHED; after a stop or a reboot run it again:
#   setsid <this file> <checkout holding the registration> </dev/null >/dev/null 2>&1 &
# One engine at a time (three threads, nice 19, the agent cores, a 24 GB cap: main.x73.cross's CPU venue), inside the CPU lane
# mem_cap.sh applies (CODE must hold e0eefa2b8: no process of a game can open the NVIDIA driver). LANES=2 plays two at once:
# only while nothing trains and no other agent's gate needs the box's memory slots.
# A finished leg (its read.json exists) is skipped; a recorded cell is never replayed. Nothing here prints a score:
# each leg's output goes to $OUT/<leg>.out, which stays unread until all three legs are counted.
set -u
CODE=${1:?the checkout whose src/ holds the avg3 registration}
LANES=${LANES:-1}
[ -f "$CODE/src/utils/cpu_lane.py" ] || { echo "$CODE has no CPU lane (e0eefa2b8)" >&2; exit 2; }
OUT=/home/goodlad/gen3ai_archive/avg_2026-12-22/legs
ROOT=/home/goodlad/gen3ai_archive/avg_2026-12-22/_ledger
PIN=/home/goodlad/dev/gen3ai-reads/x72_kakuna_15136b61
export CUDA_VISIBLE_DEVICES="" PYTHONPATH=$CODE/src
export GEN3AI_PYTHON=/home/goodlad/miniconda3/envs/gen3ai_torch28/bin/python3
mkdir -p "$OUT"; cd "$CODE" || exit 2
exec 9>"$OUT/lock"; flock -n 9 || { echo "$(date '+%F %T') REFUSED: another run_legs.sh holds the lock" >> "$OUT/status"; exit 3; }
say() { echo "$(date '+%F %T') $*" >> "$OUT/status"; }
say "START pid $$ code $(git rev-parse --short HEAD) lanes $LANES"
leg() {
    if [ -f "$OUT/$1/read.json" ]; then say "$1 already counted"; return 0; fi
    say "$1 drive starts"
    "$GEN3AI_PYTHON" -m main.refcal.cross drive --registration avg3 --leg "$1" --pin-dir "$PIN" \
        --work-dir "$OUT/$1" --ledger-root "$ROOT" --device cpu >> "$OUT/$1.out" 2>&1 9>&-
    say "$1 drive exit $?"
}
for l in forum72 heldout72_hpfix p72; do
    while [ "$(jobs -rp | wc -l)" -ge "$LANES" ]; do wait -n; done
    leg "$l" &
done
wait
n=$(ls "$OUT"/*/read.json 2>/dev/null | wc -l)
say "END counted legs $n of 3"
[ "$n" = 3 ]
