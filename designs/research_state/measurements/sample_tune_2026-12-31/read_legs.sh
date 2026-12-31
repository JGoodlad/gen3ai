#!/usr/bin/env bash
# SAMPLE-TUNE: the reads after the last fork (PREREG.md §7), COOL's gate_chain.sh and gate_legs.sh in one. One leg at a time, on
# the card, under the lease; every output goes to a file (a leg prints a grand mean: read blind until gate.json exists).
#   read_legs.sh <lease token file>
# 0. main holds the armed manifests (9 rows) and the read pin's checkout verifies; every file loads at the pin (CPU)
# 1. the two smogon32 legs and the three U legs -> tune_rule.py gate, ONCE, to gate.json
# 2. the pool leg (REPORTED) -> the same gate again with --pool; it must print the same classes
# Any non-zero exit is a HOLD: nothing further runs, the lease is not released. The Kakuna read is a separate command (§8).
set -u
MAIN=/home/goodlad/dev/gen3ai
PY=/home/goodlad/miniconda3/envs/gen3ai_torch28/bin/python3
P=/home/goodlad/dev/gen3ai-worktrees/sample_tune_readpin
W=/home/goodlad/gen3ai_archive/sample_tune
D=$MAIN/designs/research_state/measurements/sample_tune_2026-12-31
TOKF=${1:?usage: read_legs.sh <lease token file>}
say() { printf '%s SAMPX: %s\n' "$(date '+%F %T')" "$*" >> "$W/gate.status"; }
hold() { say "HOLD: $*"; exit 1; }
cd "$MAIN" || exit 1
mkdir -p "$W"
export PYTHONPATH="$MAIN/src" GEN3AI_GPU_LEASE_TOKEN_FILE="$TOKF"; unset CUDA_VISIBLE_DEVICES GEN3AI_MODELS_DIR
cpu() { CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 "$PY" "$@"; }
[ -s "$TOKF" ] || hold "no lease token file at $TOKF"
[ ! -e "$W/gate.json" ] || hold "gate.json exists: the gate is read once"
[ -z "$(git -C "$MAIN" status --porcelain -- "$D")" ] || hold "the registration directory differs from main's commit"
cpu "$D/make_files.py" check > "$W/make_files_check.log" 2>&1 || hold "a file is not the manifests' (make_files_check.log)"
cpu "$D/tune_rule.py" selfcheck > "$W/selfcheck.log" 2>&1 || hold "tune_rule.py selfcheck failed"
cpu -m main.refcal.cross load-check --registration samp_tune --pin-dir "$P" > "$W/load_check.log" 2>&1 || hold "a file does not load at the read pin (load_check.log)"
leg() {  # leg <registration> <leg>
  local w="$W/$1_$2" t0 rc
  [ -f "$w/read.json" ] && { say "SKIP $1 $2: its one look is spent"; return 0; }
  say "START $1 $2"; t0=$(date +%s)
  "$PY" -m main.refcal.cross drive --registration "$1" --leg "$2" --pin-dir "$P" --work-dir "$w" --ledger-root "$W/_ledger" --device cuda > "$w.out" 2>&1 < /dev/null
  rc=$?; say "END $1 $2: drive exit $rc after $(( $(date +%s) - t0 )) s"
  [ "$rc" = 0 ] || hold "$1 $2 exited $rc (re-running this script resumes it: recorded batches are skipped)"
}
leg samp_tune smogon32; leg samp_tune_s2 smogon32
for l in forum72 heldout72_hpfix p72; do leg samp_tune "$l"; done
r() { echo "$W/$1_$2/report.json"; }
ARGS=(--s "$(r samp_tune smogon32)" "$(r samp_tune_s2 smogon32)" --u "$(r samp_tune forum72)" "$(r samp_tune heldout72_hpfix)" "$(r samp_tune p72)")
cpu "$D/tune_rule.py" gate "${ARGS[@]}" --out "$W/gate.json" > "$W/gate.out" 2>&1 || hold "the gate exited $? (gate.out)"
say "GATE READ"
leg samp_tune pool
cpu "$D/tune_rule.py" gate "${ARGS[@]}" --pool "$(r samp_tune pool)" --out "$W/gate_with_pool.json" > "$W/gate_with_pool.out" 2>&1 || hold "the second gate exited $?"
cpu -c "import json;a,b=(json.load(open('$W/'+f)) for f in ('gate.json','gate_with_pool.json'));k=('label','S_class','U_class','S','U');raise SystemExit(0 if all(a[x]==b[x] for x in k) else 1)" || hold "the second gate differs from the first"
say "READ CHAIN COMPLETE: the class is in gate.json; the lease is still held"
