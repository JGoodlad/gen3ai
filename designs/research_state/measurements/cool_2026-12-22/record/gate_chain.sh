#!/usr/bin/env bash
# COOL, PREREG section 7 items 2-3 after the files amendment has landed: the three U legs, cool_rule.py gate ONCE,
# the pool leg (REPORTED), the second gate (must print the same class), then the lease release. Stops at the first
# non-zero exit (a failed step releases nothing: the agent decides). Prints no leg text; the class is in gate.json.
#   gate_chain.sh <lease token file>
set -u
MAIN=/home/goodlad/dev/gen3ai; PY=/home/goodlad/miniconda3/envs/gen3ai_torch28/bin/python3
W=/home/goodlad/gen3ai_archive/cool; TOKF=${1:?token file}
D=$MAIN/designs/research_state/measurements/cool_2026-12-22
say() { printf '%s COOLC: %s\n' "$(date '+%F %T')" "$*" >> "$W/gate.status"; }
cd "$MAIN" || exit 1
n=$(CUDA_VISIBLE_DEVICES="" "$PY" -c "import json;print(len(json.load(open('$D/files.json'))['calibrated']))")
[ "$n" = 6 ] || { say "HOLD: main's files.json holds $n calibrated rows, not 6: the files amendment has not landed"; exit 1; }
[ ! -e "$W/gate.json" ] || { say "HOLD: gate.json exists: the gate is read once"; exit 1; }
bash "$W/gate_legs.sh" "$TOKF" forum72 heldout72_hpfix p72 || exit 1
tail -1 "$W/gate.status" | grep -q 'LEGS COMPLETE: cool forum72 heldout72_hpfix p72' || { say "HOLD: the U legs did not complete"; exit 1; }
export PYTHONPATH=$MAIN/src; L="$W/leg_forum72/report.json $W/leg_heldout72_hpfix/report.json $W/leg_p72/report.json"
CUDA_VISIBLE_DEVICES="" "$PY" "$D/cool_rule.py" gate --legs $L --out "$W/gate.json" > "$W/gate.out" 2>&1; rc=$?
say "GATE READ: exit $rc"; [ "$rc" = 0 ] || exit 1
bash "$W/gate_legs.sh" "$TOKF" pool || exit 1
CUDA_VISIBLE_DEVICES="" "$PY" "$D/cool_rule.py" gate --legs $L --pool "$W/leg_pool/report.json" --out "$W/gate_with_pool.json" > "$W/gate_with_pool.out" 2>&1; rc=$?
say "GATE WITH POOL READ: exit $rc"; [ "$rc" = 0 ] || exit 1
same=$(CUDA_VISIBLE_DEVICES="" "$PY" -c "import json;a=json.load(open('$W/gate.json'));b=json.load(open('$W/gate_with_pool.json'));print('SAME' if (a['class'],a['D_pp'],a['lo_pp'],a['hi_pp'])==(b['class'],b['D_pp'],b['lo_pp'],b['hi_pp']) else 'DIFFERENT')")
say "SECOND GATE: class, D and interval $same as gate.json"; [ "$same" = SAME ] || exit 1
GEN3AI_GPU_LEASE_TOKEN_FILE="$TOKF" scripts/ops/gpu_lease.sh release > "$W/release.out" 2>&1; rc=$?
say "LEASE RELEASE: exit $rc; status $(scripts/ops/gpu_lease.sh status 2>&1 | head -1 | cut -c1-60)"
say "CHAIN COMPLETE"
