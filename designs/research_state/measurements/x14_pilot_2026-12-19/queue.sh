#!/usr/bin/env bash
# X14-P (designs/research_state/measurements/x14_pilot_2026-12-19/SCREEN.md): the four fresh runs, one at a time, in the
# order given, through the real launcher at the registered pin. HOLD on the first failure. Cells: <off|on>_s<seed>.
set -u
MAIN=/home/goodlad/dev/gen3ai
S=/tmp/claude-1000/-home-goodlad-dev-gen3ai/4b7f33cf-798a-4092-8287-751835e7f926/scratchpad/x14p
PY=/home/goodlad/miniconda3/envs/gen3ai_torch28/bin/python3
PIN=136f01e7136dd23ef1b671898f1c8c6bc4f294a2
cd "$MAIN" || exit 1
echo $$ > "$S/queue.pid"
unset CUDA_VISIBLE_DEVICES PYTORCH_CUDA_ALLOC_CONF GEN3AI_MODELS_DIR
export PYTHONPATH=$MAIN/src
export GEN3AI_GPU_LEASE_TOKEN_FILE=$S/.lease
TRAINER=$("$PY" -m utils.core_split trainer-cpus)
[ -n "$TRAINER" ] || { echo "[x14p] HOLD: no trainer cpu list" | tee -a "$S/queue.log"; exit 3; }
[ "$(nice)" = 0 ] || { echo "[x14p] HOLD: shell nice $(nice)" | tee -a "$S/queue.log"; exit 3; }
snap() {
  { echo "== $1 $(date '+%F %T')"; uptime; scripts/ops/mem_cap.sh --status 2>&1 | head -12
    nvidia-smi --query-gpu=memory.used,utilization.gpu,temperature.gpu --format=csv,noheader
    nvidia-smi --query-compute-apps=pid,name,used_memory --format=csv,noheader
    ps -eo pid,ni,psr,pcpu,rss,comm --sort=-pcpu | head -12; df -h "$MAIN/models" | tail -1; } >> "$S/box_state.log" 2>&1
}
echo "[x14p] pin $PIN trainer cpus $TRAINER start $(date '+%F %T') cells: $*" | tee -a "$S/queue.log"
for CELL in "$@"; do
  ARM=${CELL%%_*}; SEED=${CELL#*_s}
  NAME=rb_x14p_${ARM}_s${SEED}
  ARGV="--arch production --behaviour-check warn --checkpoint-every-steps 500000 --restart-interval-hours 6 --device cuda --log-level periodic --pin-commit $PIN --seed $SEED --run-name $NAME"
  if [ "$ARM" = on ]; then ARGV="$ARGV --steps 18000000 --overlap-collect"; else ARGV="$ARGV --steps 15000000"; fi
  [ "$ARGV" = "$(cat "$MAIN/designs/research_state/measurements/x14_pilot_2026-12-19/launch_proof/$CELL.argv")" ] \
    || { echo "[x14p] $CELL HOLD: argv differs from the registered one" | tee -a "$S/queue.log"; exit 3; }
  if [ -e "$MAIN/models/$NAME" ]; then echo "[x14p] $CELL HOLD: $NAME already exists" | tee -a "$S/queue.log"; exit 3; fi
  "$PY" -m main.checkargs --argv "$ARGV" > "$S/logs/$CELL.checkargs.log" 2>&1 || { echo "[x14p] $CELL HOLD: checkargs refused" | tee -a "$S/queue.log"; exit 3; }
  "$PY" -m main.launcher --dry-run $ARGV > "$S/logs/$CELL.dryrun.log" 2>&1 < /dev/null
  grep -q "would launch" "$S/logs/$CELL.dryrun.log" && ! grep -q "would NOT launch" "$S/logs/$CELL.dryrun.log" \
    || { echo "[x14p] $CELL HOLD: the launcher dry run refused" | tee -a "$S/queue.log"; exit 3; }
  snap "before $CELL"; T0=$(date +%s)
  echo "[x14p] $CELL START $(date '+%F %T') argv: $ARGV" | tee -a "$S/queue.log"
  ( for T in 900 3600 7200; do sleep $T; [ -d "$MAIN/models/$NAME" ] || exit 0
      { echo "== $CELL +${T}s $(date '+%F %T')"; X14P_RUN=$NAME "$PY" "$S/livecheck.py"; uptime; } >> "$S/logs/$CELL.live.log" 2>&1
    done ) &
  LIVE=$!
  taskset -c "$TRAINER" scripts/ops/gpu_lock.sh scripts/ops/mem_cap.sh --max-run-s 21600 40 \
    "$PY" -m main.launcher $ARGV > "$S/logs/$CELL.launcher.log" 2>&1 < /dev/null; RC=$?
  kill "$LIVE" 2>/dev/null
  snap "after $CELL"
  echo "[x14p] $CELL rc=$RC wall_min=$(( ($(date +%s) - T0) / 60 )) end $(date '+%F %T')" | tee -a "$S/queue.log"
  [ $RC -eq 0 ] || { echo "[x14p] HOLD: $CELL launcher rc=$RC" | tee -a "$S/queue.log"; exit 11; }
  [ -f "$MAIN/models/$NAME/final_model.zip" ] || { echo "[x14p] HOLD: $CELL has no final_model.zip" | tee -a "$S/queue.log"; exit 12; }
done
echo "[x14p] QUEUE DONE $(date '+%F %T')" | tee -a "$S/queue.log"
