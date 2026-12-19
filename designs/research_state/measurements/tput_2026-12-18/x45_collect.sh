#!/usr/bin/env bash
# X45 (b): the 10-19 `collect` cell (gpu_bench_suite _phase collect: the real trainer's rollout, 256 envs, fixture pool)
# re-run OFF / ON (--t2-grouped-opponents in the trainer argv), at pool 20 and pool 5. Cells: p<POOL>_<off|on>_r<N>.
# Nice 0 on the TRAINER cores; each cell its own process, gpu_lock + mem_cap.
set -u
WT=/home/goodlad/dev/gen3ai-tput
OUT=/home/goodlad/gen3ai_archive/tput_2026-12-18
X=$OUT/x45/collect
PY=/home/goodlad/miniconda3/envs/gen3ai_torch28/bin/python3
TIMED=${TIMED:-6}
mkdir -p "$X"
cd "$WT" || exit 1
echo $$ > "$X/queue.pid"
export PYTHONPATH=$WT/src
export GEN3AI_GPU_LEASE_TOKEN_FILE=$OUT/.lease
TRAINER=$("$PY" -m utils.core_split trainer-cpus)
snap() {
  { echo "== $1 $(date '+%F %T')"; uptime; scripts/ops/mem_cap.sh --status 2>&1 | head -12
    nvidia-smi --query-gpu=memory.used,utilization.gpu,temperature.gpu --format=csv,noheader
    ps -eo pid,ni,psr,pcpu,rss,comm --sort=-pcpu | head -12; } >> "$X/box_state.log" 2>&1
}
echo "[collect] commit $(git rev-parse HEAD) trainer cpus $TRAINER timed $TIMED start $(date '+%F %T')" | tee -a "$X/queue.log"
for CELL in "$@"; do
  P=${CELL#p}; P=${P%%_*}; ARM=${CELL#*_}; ARM=${ARM%%_*}
  FINE=0; case "$P" in *f) FINE=1; P=${P%f} ;; esac          # p20f_* = the finer buckets 8,16,32,64,256
  D=$X/$CELL; mkdir -p "$D"
  EXTRA='[]'
  [ "$ARM" = on ] && EXTRA='["--t2-grouped-opponents"]'
  [ "$FINE" = 1 ] && [ "$ARM" = off ] && EXTRA='["--t2-buckets", "8,16,32,64,256"]'
  [ "$FINE" = 1 ] && [ "$ARM" = on ] && EXTRA='["--t2-buckets", "8,16,32,64,256", "--t2-grouped-opponents"]'
  "$PY" - "$D" "$CELL" "$P" "$EXTRA" "$TIMED" <<'PYEOF'
import json, sys
from agents.training.gpu_bench_suite import PRODUCTION_ARGV, FULL
d, cell, pool, extra, timed = sys.argv[1], sys.argv[2], int(sys.argv[3]), json.loads(sys.argv[4]), int(sys.argv[5])
rows = FULL["n_envs"] * FULL["n_steps"]
cfg = {"name": cell, "device": "cuda", "quick": False, "argv": PRODUCTION_ARGV, "out": f"{d}/{cell}.json",
       "warm": 1, "timed": timed, "steps": rows * (1 + timed + 2), "seed": FULL["seed"], "pool_snapshots": pool,
       "pool_win_rate": FULL["pool_win_rate"], "extra": extra, "scratch": f"{d}/scratch_run"}
json.dump(cfg, open(f"{d}/{cell}.cfg.json", "w"), indent=1)
PYEOF
  snap "before $CELL"; T0=$(date +%s)
  taskset -c "$TRAINER" scripts/ops/gpu_lock.sh scripts/ops/mem_cap.sh --max-run-s 4500 40 \
    "$PY" -u -m agents.training.gpu_bench_suite _phase collect "$D/$CELL.cfg.json" > "$D/$CELL.log" 2>&1; RC=$?
  snap "after $CELL"
  echo "[collect] $CELL rc=$RC wall_min=$(( ($(date +%s) - T0) / 60 )) end $(date '+%F %T')" | tee -a "$X/queue.log"
  [ $RC -eq 0 ] || { echo "[collect] HOLD: $CELL rc=$RC" | tee -a "$X/queue.log"; exit 11; }
done
echo "[collect] QUEUE DONE $(date '+%F %T')" | tee -a "$X/queue.log"
