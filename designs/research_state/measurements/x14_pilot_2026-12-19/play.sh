#!/usr/bin/env bash
# X14-P's read games (SCREEN §5, §6): main.h2h play-many on CPU, panel home72, into the read's own ledger.
# usage: play.sh <tag> <cells.json> <pairs> [<cells.json> <pairs> ...]; re-running resumes (each cell its own request).
set -u
MAIN=/home/goodlad/dev/gen3ai
S=/tmp/claude-1000/-home-goodlad-dev-gen3ai/4b7f33cf-798a-4092-8287-751835e7f926/scratchpad/x14p
ST=$HOME/gen3ai_archive/x14_pilot_2026-12-19
PY=/home/goodlad/miniconda3/envs/gen3ai_torch28/bin/python3
cd "$MAIN" || exit 1
export PYTHONPATH=$MAIN/src CUDA_VISIBLE_DEVICES="" 
A=$("$PY" -m utils.core_split agent-cpus)
TAG=$1; shift
echo $$ > "$S/read/$TAG.pid"
while [ $# -ge 2 ]; do
  CELLS=$1; PAIRS=$2; shift 2
  NAME=$(basename "$CELLS" .json)
  for TRY in 1 2 3 4 5 6; do
    echo "[read] $TAG $NAME pairs $PAIRS try $TRY start $(date '+%F %T')" >> "$S/read/$TAG.log"
    nice -n 19 taskset -c "$A" scripts/ops/mem_cap.sh --max-run-s 6900 6 "$PY" -m main.h2h play-many --cells "$CELLS" \
      --pairs "$PAIRS" --batch-pairs 100 --panel home72 --device cpu --torch-threads 3 --purpose ab --label x14p \
      --out "$ST/ledger" > "$S/read/$TAG.$NAME.try$TRY.out" 2>&1; RC=$?
    echo "[read] $TAG $NAME try $TRY rc=$RC end $(date '+%F %T')" >> "$S/read/$TAG.log"
    [ $RC -eq 0 ] && break
    [ $RC -eq 89 ] || { echo "[read] HOLD $TAG $NAME rc=$RC" >> "$S/read/$TAG.log"; exit 11; }
  done
  [ $RC -eq 0 ] || { echo "[read] HOLD $TAG $NAME not done after 6 tries" >> "$S/read/$TAG.log"; exit 12; }
done
echo "[read] $TAG DONE $(date '+%F %T')" >> "$S/read/$TAG.log"
