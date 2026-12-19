#!/usr/bin/env bash
# X14 throughput A/B (README 3.1 with finding 13's --behaviour-check warn): forks of X26 @ 380,000,195, 15 updates each,
# through the real launcher at pin = the worktree's HEAD, runs under a scratch archive (never models/).
# Cells: <off|on>_r<N>; run in the order given (interleave: off_r1 on_r1 on_r2 off_r2). HOLD on the first failure.
set -u
WT=/home/goodlad/dev/gen3ai-tput
OUT=/home/goodlad/gen3ai_archive/tput_2026-12-18
X=$OUT/x14
PY=/home/goodlad/miniconda3/envs/gen3ai_torch28/bin/python3
cd "$WT" || exit 1
echo $$ > "$X/queue.pid"
export PYTHONPATH=$WT/src
export GEN3AI_MODELS_DIR=$X/runs
export GEN3AI_GPU_LEASE_TOKEN_FILE=$OUT/.lease
PIN=$(git rev-parse HEAD)
TRAINER=$("$PY" -m utils.core_split trainer-cpus)      # the launch kit's pin (launch_x35.sh): taskset around the launcher
CKPT=/home/goodlad/dev/gen3ai/models/rb_x26_s2601/checkpoints/checkpoint_380000195_steps.zip
STEPS=$((380000195 + 15 * 98304))
mkdir -p "$GEN3AI_MODELS_DIR" "$X/logs"
snap() {
  { echo "== $1 $(date '+%F %T')"; uptime; scripts/ops/mem_cap.sh --status 2>&1 | head -12
    nvidia-smi --query-gpu=memory.used,utilization.gpu,temperature.gpu --format=csv,noheader
    ps -eo pid,ni,psr,pcpu,rss,comm --sort=-pcpu | head -12; df -h "$X" | tail -1; } >> "$X/box_state.log" 2>&1
}
echo "[x14] pin $PIN trainer cpus $TRAINER start $(date '+%F %T') cells: $*" | tee -a "$X/queue.log"
for CELL in "$@"; do
  ARM=${CELL%%_*}; REP=${CELL#*_}
  NAME=rb_x14ab3_${ARM}_${REP}_s2601
  ARGV="--model $CKPT --steps $STEPS --device cuda --run-name $NAME --pin-commit $PIN --restart-interval-hours 24 --eval-freq 1000000000 --snapshot-ladder-games 0 --behaviour-check warn"
  [ "$ARM" = on ] && ARGV="$ARGV --overlap-collect"
  if [ -e "$GEN3AI_MODELS_DIR/$NAME" ]; then echo "[x14] $CELL HOLD: $NAME already exists" | tee -a "$X/queue.log"; exit 3; fi
  "$PY" -m main.checkargs --argv "$ARGV" > "$X/logs/$CELL.checkargs.log" 2>&1 || { echo "[x14] $CELL HOLD: checkargs refused" | tee -a "$X/queue.log"; exit 3; }
  "$PY" -m main.launcher --dry-run $ARGV > "$X/logs/$CELL.dryrun.log" 2>&1 < /dev/null
  grep -q "would launch" "$X/logs/$CELL.dryrun.log" && ! grep -q "would NOT launch" "$X/logs/$CELL.dryrun.log" \
    || { echo "[x14] $CELL HOLD: the launcher dry run refused" | tee -a "$X/queue.log"; exit 3; }
  snap "before $CELL"; T0=$(date +%s)
  echo "[x14] $CELL START $(date '+%F %T') argv: $ARGV" | tee -a "$X/queue.log"
  taskset -c "$TRAINER" scripts/ops/gpu_lock.sh scripts/ops/mem_cap.sh --max-run-s 5400 40 \
    "$PY" -m main.launcher $ARGV > "$X/logs/$CELL.launcher.log" 2>&1 < /dev/null; RC=$?
  snap "after $CELL"
  echo "[x14] $CELL rc=$RC wall_min=$(( ($(date +%s) - T0) / 60 )) end $(date '+%F %T')" | tee -a "$X/queue.log"
  [ $RC -eq 0 ] || { echo "[x14] HOLD: $CELL launcher rc=$RC" | tee -a "$X/queue.log"; exit 11; }
done
echo "[x14] QUEUE DONE $(date '+%F %T')" | tee -a "$X/queue.log"
