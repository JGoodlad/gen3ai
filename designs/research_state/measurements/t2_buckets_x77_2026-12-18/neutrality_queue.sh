#!/usr/bin/env bash
# Behaviour neutrality of --t2-buckets 8,16,32,64,256 at pin 9e97cad5: the same seeded first rollouts of the arms' fork,
# recorded by neutrality_rollout.py in a checkout at the pin, once per cell. Cells: <off|on|b3>_<tag> (b3 = the third set,
# 8,16,64,256). HOLD on a failure.
# DEVICE=cpu SMALL=1 is the harness's own CPU smoke (a tiny shape; nothing is read from it).
set -u
MAIN=/home/goodlad/dev/gen3ai
WT=/home/goodlad/dev/gen3ai-reads/buckets_pin_9e97cad5
OUT=/home/goodlad/gen3ai_archive/buckets_2026-12-18
N=$OUT/neutrality
PY=/home/goodlad/miniconda3/envs/gen3ai_torch28/bin/python3
PARENT=$MAIN/models/rb_x76_swapdose_s7382/final_model.zip
STEPS=$((620061733 + 16 * 98304))
SEED=9182
BUCKETS=8,16,32,64,256
DEVICE=${DEVICE:-cuda}
ROLLOUTS=${ROLLOUTS:-2}
cd "$MAIN" || exit 1                                   # the launcher's child stands in the launching checkout
[ "$(git -C "$WT" rev-parse HEAD)" = 9e97cad5709da21a1f9d4d8846096c87eb17b1d0 ] || { echo "HOLD: $WT is not at the pin"; exit 3; }
export PYTHONPATH=$WT/src
export GEN3AI_MODELS_DIR=$N/runs
export GEN3AI_GPU_LEASE_TOKEN_FILE=$OUT/.lease
export GEN3AI_PYTHON=$PY OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_WAIT_POLICY=passive PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
mkdir -p "$N/runs" "$N/logs"
for CELL in "$@"; do
  ARM=${CELL%%_*}
  D=$N/$CELL; RUN=$N/runs/rb_bucketsneut_${CELL}_s${SEED}
  if [ -e "$D" ] || [ -e "$RUN" ]; then echo "[neutrality] $CELL HOLD: already exists" | tee -a "$N/queue.log"; exit 3; fi
  mkdir -p "$D"
  "$PY" - "$D" "$CELL" "$ARM" "$RUN" "$PARENT" "$STEPS" "$SEED" "$BUCKETS" "$DEVICE" "$ROLLOUTS" "${SMALL:-0}" <<'PYEOF'
import json, sys
d, cell, arm, run, parent, steps, seed, buckets, device, rollouts, small = sys.argv[1:12]
# the argv the launcher handed the child of arm off_r1 (read from /proc/<child>/cmdline), with this cell's run name and dir
argv = ["--model", parent, "--steps", steps, "--device", device, "--trunk-precision", "fp32", "--seed", seed,
        "--run-name", run.rsplit("/", 1)[1], "--n-envs", "256", "--rollout-target-samples", "98304",
        "--trainee-slots", "1", "--t2-lanes", "0", "--grad-accum-steps", "32", "--n-epochs", "10", "--min-lr", "1e-05",
        "--weight-decay", "1e-05", "--clip-range", "0.15", "--clip-range-vf", "none", "--ent-coef", "0.0", "--self-play",
        "--no-overlap-collect", "--behaviour-check", "warn", "--rust-env-refusal-budget", "64",
        "--rust-env-respawn-budget", "2", "--checkpoint-every-steps", "1000000", "--eval-shard-games", "25",
        "--n-sentinels", "5", "--snapshot-ladder-games", "100", "--keep-eval-snapshots", "10",
        "--keep-eval-trace-steps", "0", "--keep-stalls", "50", "--keep-crashes", "10", "--forensic-win-quota", "5",
        "--forensic-loss-quota", "10", "--forensic-draw-quota", "5", "--value-sidecar", "auto",
        "--value-sidecar-fraction", "0.015625", "--value-sidecar-seed", "0", "--team-wr-tracking", "--adaptive-batch",
        "off", "--adaptive-batch-target", "1.0", "--adaptive-batch-band", "2.0", "--adaptive-batch-min-accum", "1",
        "--adaptive-batch-max-accum", "32", "--adaptive-batch-every", "4", "--opp-belief-moves-weight", "1.0",
        "--self-play-temp", "1.0", "--pfsp-scale", "0.0", "--team-block-episodes", "1", "--run-dir", run]
if arm == "on":
    argv += ["--t2-buckets", buckets]
if arm == "b3":
    argv += ["--t2-buckets", "8,16,64,256"]
if small == "1":
    i = argv.index("--n-envs"); argv[i + 1] = "8"
    i = argv.index("--rollout-target-samples"); argv[i + 1] = "256"
    argv += ["--no-compile-trainer"]
    if arm == "on":
        argv[argv.index("--t2-buckets") + 1] = "2,4,8"
json.dump({"out": d, "rollouts": int(rollouts), "trainer_argv": argv}, open(f"{d}/{cell}.cfg.json", "w"), indent=1)
PYEOF
  T0=$(date +%s)
  echo "[neutrality] $CELL START $(date '+%F %T') device $DEVICE" | tee -a "$N/queue.log"
  if [ "$DEVICE" = cuda ]; then
    TRAINER=$(PYTHONPATH=$MAIN/src "$PY" -m utils.core_split trainer-cpus)    # the pin has no utils.core_split
    [ -n "$TRAINER" ] || { echo "[neutrality] HOLD: no trainer CPU list" | tee -a "$N/queue.log"; exit 3; }
    taskset -c "$TRAINER" scripts/ops/gpu_lock.sh scripts/ops/mem_cap.sh --max-run-s 3600 24 \
      "$PY" -u "$OUT/bin/neutrality_rollout.py" "$D/$CELL.cfg.json" > "$N/logs/$CELL.log" 2>&1 < /dev/null; RC=$?
  else
    AGENT=$(PYTHONPATH=$MAIN/src "$PY" -m utils.core_split agent-cpus)
    CUDA_VISIBLE_DEVICES="" nice -n 19 taskset -c "$AGENT" scripts/ops/mem_cap.sh --max-run-s 2400 24 \
      "$PY" -u "$OUT/bin/neutrality_rollout.py" "$D/$CELL.cfg.json" > "$N/logs/$CELL.log" 2>&1 < /dev/null; RC=$?
  fi
  echo "[neutrality] $CELL rc=$RC wall_min=$(( ($(date +%s) - T0) / 60 )) end $(date '+%F %T')" | tee -a "$N/queue.log"
  [ $RC -eq 0 ] && [ -e "$D/DONE" ] || { echo "[neutrality] HOLD: $CELL rc=$RC" | tee -a "$N/queue.log"; exit 11; }
  rm -rf "$RUN/snapshots"                               # the seeded pool copy (1.07 GiB a cell): scratch
done
echo "[neutrality] QUEUE DONE $(date '+%F %T')" | tee -a "$N/queue.log"
