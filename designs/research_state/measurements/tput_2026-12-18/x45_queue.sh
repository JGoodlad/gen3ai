#!/usr/bin/env bash
# X45 (b) GPU read at main fb4650f0f (worktree gen3ai-tput): grouped_cuda_test + grouped_benchmark cells.
# Runs at nice 0 on the TRAINER cores (launch-shaped benchmark); every GPU command through gpu_lock.sh with the lease.
set -u
WT=/home/goodlad/dev/gen3ai-tput
OUT=/home/goodlad/gen3ai_archive/tput_2026-12-18
X=$OUT/x45
PY=/home/goodlad/miniconda3/envs/gen3ai_torch28/bin/python3
cd "$WT" || exit 1
echo $$ > "$X/queue.pid"
export PYTHONPATH=$WT/src
export GEN3AI_GPU_LEASE_TOKEN_FILE=$OUT/.lease
TRAINER=$("$PY" -m utils.core_split trainer-cpus)
snap() {  # what else is on the box
  { echo "== $1 $(date '+%F %T')"; uptime; scripts/ops/mem_cap.sh --status 2>&1 | head -12
    nvidia-smi --query-gpu=memory.used,utilization.gpu,temperature.gpu --format=csv,noheader
    ps -eo pid,ni,psr,pcpu,rss,comm --sort=-pcpu | head -12; } >> "$X/box_state.log" 2>&1
}
echo "[x45] commit $(git rev-parse HEAD) trainer cpus $TRAINER start $(date '+%F %T')" | tee -a "$X/queue.log"
for CELL in "$@"; do
  snap "before $CELL"
  T0=$(date +%s)
  case "$CELL" in
    cuda_test)
      GEN3AI_TEST_ALLOW_GPU=1 taskset -c "$TRAINER" scripts/ops/gpu_lock.sh scripts/ops/mem_cap.sh --max-run-s 3600 24 \
        "$PY" -m pytest src/agents/inference/service/grouped_cuda_test.py -q -rA -p no:cacheprovider \
        --junitxml "$X/cuda_test.junit.xml" > "$X/cuda_test.log" 2>&1; RC=$? ;;
    pool*)
      P=${CELL#pool}; P=${P%%_*}; B=${CELL#*_b}; B=${B//-/,}
      taskset -c "$TRAINER" scripts/ops/gpu_lock.sh scripts/ops/mem_cap.sh --max-run-s 6000 24 \
        "$PY" src/agents/inference/service/grouped_benchmark.py --opp-slots "$P" --buckets "$B" --blocks 12 \
        --json "$X/$CELL.json" > "$X/$CELL.log" 2>&1; RC=$? ;;
    *) echo "unknown cell $CELL"; RC=2 ;;
  esac
  snap "after $CELL"
  echo "[x45] $CELL rc=$RC wall_min=$(( ($(date +%s) - T0) / 60 )) end $(date '+%F %T')" | tee -a "$X/queue.log"
done
echo "[x45] QUEUE DONE $(date '+%F %T')" | tee -a "$X/queue.log"
