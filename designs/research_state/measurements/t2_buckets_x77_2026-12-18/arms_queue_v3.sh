#!/usr/bin/env bash
# Finer T2 buckets (8,16,32,64,256) at X77's pin and recipe: paired forks of X76's round-8 final of lineage 7382
# (models/rb_x76_swapdose_s7382/final_model.zip, sha256 606011f5...; the archive copy is byte-identical but has no pool
# beside it), X77's round-1 argv with a scratch run name, seed 9182 and +16 rollouts, through the real launcher from the
# main checkout with --pin-commit 9e97cad5 (X77's form). ON = + --t2-buckets 8,16,32,64,256.
# Cells: <off|on|b3>_r<N>, run in the order given. HOLD on the first failure. v3 of arms_queue.sh: arm b3 is a THIRD bucket set,
# 8,16,64,256 (the orchestrator's addition of 18:59, for future fresh runs); COLD names the cells that compile cold. As v2: the memory cap is declared per cell
# (24 GiB warm; on_r1, the cold compile, 36 GiB, lowered to 25 GiB at its first dump) so that the three capped units of the
# CPU read lane on the agent cores are admitted beside every arm's measured cycles (the heavy slots admit by declared memory).
set -u
MAIN=/home/goodlad/dev/gen3ai
OUT=/home/goodlad/gen3ai_archive/buckets_2026-12-18
PY=/home/goodlad/miniconda3/envs/gen3ai_torch28/bin/python3
PIN=9e97cad5709da21a1f9d4d8846096c87eb17b1d0
PARENT=$MAIN/models/rb_x76_swapdose_s7382/final_model.zip
FORK_STEP=620061733
STEPS=$((FORK_STEP + 16 * 98304))
SEED=9182
BUCKETS=8,16,32,64,256
CACHE=$HOME/.cache/gen3ai/compile_shared
cd "$MAIN" || exit 1
echo $$ > "$OUT/queue_v3.pid"
export PYTHONPATH=$MAIN/src
export GEN3AI_MODELS_DIR=$OUT/runs
export GEN3AI_GPU_LEASE_TOKEN_FILE=$OUT/.lease
TRAINER=$("$PY" -m utils.core_split trainer-cpus)      # the launch kit's pin: taskset around the launcher
mkdir -p "$GEN3AI_MODELS_DIR" "$OUT/logs"
snap() {
  { echo "== $1 $(date '+%F %T')"; uptime; scripts/ops/mem_cap.sh --status 2>&1 | head -12
    nvidia-smi --query-gpu=memory.used,utilization.gpu,temperature.gpu --format=csv,noheader
    ps -eo pid,ni,psr,pcpu,rss,comm --sort=-pcpu | head -12; df -h "$OUT" | tail -1
    for e in "$CACHE"/*/; do echo "cache $(basename "$e") $(du -sm "$e" | cut -f1) MiB last_used $(date -r "$e/.last_used" '+%F %T' 2>/dev/null)"; done
  } >> "$OUT/box_state.log" 2>&1
}
echo "[buckets] main $(git rev-parse HEAD) pin $PIN trainer cpus $TRAINER start $(date '+%F %T') cells: $*" | tee -a "$OUT/queue.log"
for CELL in "$@"; do
  ARM=${CELL%%_*}; REP=${CELL#*_}
  NAME=rb_buckets_${ARM}_${REP}_s${SEED}
  ARGV="--restart-interval-hours 24 --pin-commit $PIN --model $PARENT --steps $STEPS --device cuda --trunk-precision fp32 --seed $SEED --run-name $NAME"
  [ "$ARM" = on ] && ARGV="$ARGV --t2-buckets $BUCKETS"
  [ "$ARM" = b3 ] && ARGV="$ARGV --t2-buckets 8,16,64,256"
  if [ -e "$GEN3AI_MODELS_DIR/$NAME" ]; then echo "[buckets] $CELL HOLD: $NAME already exists" | tee -a "$OUT/queue.log"; exit 3; fi
  [ "$(sha256sum "$PARENT" | cut -d' ' -f1)" = 606011f5af386b60251e1c98ce3243456885ecedc3ef6aafcebfa6ee871aef61 ] \
    || { echo "[buckets] $CELL HOLD: the parent's sha256 moved" | tee -a "$OUT/queue.log"; exit 3; }
  "$PY" -m main.checkargs --argv "$ARGV" > "$OUT/logs/$CELL.checkargs.log" 2>&1 || { echo "[buckets] $CELL HOLD: checkargs refused" | tee -a "$OUT/queue.log"; exit 3; }
  "$PY" -m main.launcher --dry-run $ARGV > "$OUT/logs/$CELL.dryrun.log" 2>&1 < /dev/null
  grep -q "would launch" "$OUT/logs/$CELL.dryrun.log" && ! grep -q "would NOT launch" "$OUT/logs/$CELL.dryrun.log" \
    || { echo "[buckets] $CELL HOLD: the launcher dry run refused" | tee -a "$OUT/queue.log"; exit 3; }
  snap "before $CELL"; T0=$(date +%s)
  echo "[buckets] $CELL START $(date '+%F %T') argv: $ARGV" | tee -a "$OUT/queue.log"
  # the card, sampled for the whole arm (bounded; stopped by its own PID), and the live processes' nice + affinity
  timeout 7700 bash -c 'while sleep 5; do echo "$(date "+%F %T") $(nvidia-smi --query-gpu=memory.used,utilization.gpu,temperature.gpu --format=csv,noheader,nounits | tr -d " ")"; done' \
    > "$OUT/logs/$CELL.card.log" 2>&1 &
  SAMPLER=$!
  ( sleep 240; ps -eo pid,ni,comm,args | grep "[r]b_buckets_${ARM}_${REP}_s" | while read -r p ni comm _; do
      echo "pid $p ni $ni comm $comm aff $(taskset -cp "$p" 2>/dev/null | sed 's/.*: //')"; done
  ) > "$OUT/logs/$CELL.affinity.log" 2>&1 &
  CAP=24; case " ${COLD:-b3_r1} " in *" $CELL "*) CAP=36 ;; esac
  if [ "$CAP" -gt 25 ]; then    # after the cold compile: this arm's own scope down to 25 GiB once its first dump is written
    ( for _ in $(seq 1 700); do
        sleep 10
        grep -q "^| time/" "$GEN3AI_MODELS_DIR/$NAME/launcher_child.log" 2>/dev/null || continue
        U=$(systemctl --user list-units --type=scope --no-legend 'gen3ai-capped-main.launcher-*' | awk '{print $1}' | head -1)
        CG=/sys/fs/cgroup$(systemctl --user show "$U" -p ControlGroup --value)
        ANON=$(awk '$1=="anon"{print $2}' "$CG/memory.stat")
        if [ -n "$U" ] && [ "${ANON:-99999999999}" -lt $((18 * 1024 * 1024 * 1024)) ]; then
          systemctl --user set-property --runtime "$U" MemoryMax=$((25 * 1024 * 1024 * 1024))
          echo "$(date '+%F %T') $U anon $ANON -> MemoryMax $(systemctl --user show "$U" -p MemoryMax --value)"
        else echo "$(date '+%F %T') NOT lowered: unit '$U' anon '$ANON'"; fi
        break
      done ) > "$OUT/logs/$CELL.cap_lower.log" 2>&1 &
  fi
  taskset -c "$TRAINER" scripts/ops/gpu_lock.sh scripts/ops/mem_cap.sh --max-run-s 7200 "$CAP" \
    "$PY" -m main.launcher $ARGV > "$OUT/logs/$CELL.launcher.log" 2>&1 < /dev/null; RC=$?
  kill "$SAMPLER" 2>/dev/null
  snap "after $CELL"
  echo "[buckets] $CELL rc=$RC wall_min=$(( ($(date +%s) - T0) / 60 )) end $(date '+%F %T')" | tee -a "$OUT/queue.log"
  [ $RC -eq 0 ] || { echo "[buckets] HOLD: $CELL launcher rc=$RC" | tee -a "$OUT/queue.log"; exit 11; }
done
echo "[buckets] QUEUE DONE $(date '+%F %T')" | tee -a "$OUT/queue.log"
