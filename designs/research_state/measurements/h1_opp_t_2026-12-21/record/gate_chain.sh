#!/usr/bin/env bash
# H1 OPP-T, PREREG section 7 items 2-3 in order: wait for the three U legs, h1_rule.py gate ONCE, the pool leg, the
# second gate (same class). Stops at the first non-zero exit. Prints no leg text; the class is in gate.json.
set -u
MAIN=/home/goodlad/dev/gen3ai; PY=/home/goodlad/miniconda3/envs/gen3ai_torch28/bin/python3
W=/home/goodlad/gen3ai_archive/h1_opp_t; TOKF=${1:?token file}; LP=${2:?pid of gate_legs.sh}
D=$MAIN/designs/research_state/measurements/h1_opp_t_2026-12-21
say() { printf '%s H1C: %s\n' "$(date '+%F %T')" "$*" >> "$W/gate.status"; }
while [ -d "/proc/$LP" ]; do sleep 5; done
tail -1 "$W/gate.status" | grep -q 'LEGS COMPLETE: h1_opp_t forum72 heldout72_hpfix p72' || { say "HOLD: the U legs did not complete"; exit 1; }
[ ! -e "$W/gate.json" ] || { say "HOLD: gate.json exists: the gate is read once"; exit 1; }
export PYTHONPATH=$MAIN/src; L="$W/leg_forum72/report.json $W/leg_heldout72_hpfix/report.json $W/leg_p72/report.json"
CUDA_VISIBLE_DEVICES="" "$PY" "$D/h1_rule.py" gate --legs $L --out "$W/gate.json" > "$W/gate.out" 2>&1; rc=$?
say "GATE READ: exit $rc"; [ "$rc" = 0 ] || exit 1
"$W/gate_legs.sh" "$TOKF" h1_opp_t pool || exit 1
CUDA_VISIBLE_DEVICES="" "$PY" "$D/h1_rule.py" gate --legs $L --pool "$W/leg_pool/report.json" --out "$W/gate_with_pool.json" > "$W/gate_with_pool.out" 2>&1; rc=$?
say "GATE WITH POOL READ: exit $rc"; [ "$rc" = 0 ] || exit 1
say "CHAIN COMPLETE"
