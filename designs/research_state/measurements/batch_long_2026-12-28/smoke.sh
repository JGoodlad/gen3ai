#!/usr/bin/env bash
# BATCH-LONG (DRAFT §6.2): the CPU smoke of the lever at the swap's pin. One real trainer process under --debug forks
# COOL's small smoke parent (8,194 steps, one micro-batch of 2,048 an update) with the update and the accumulation
# both x 4 and the swap's two recipe flags typed, to about four updates' worth of steps. It shows the flags TAKE on a
# fork: the buffer, the update count, the logged effective batch, the recorded dose, the magnet's column at the new
# size. It shows nothing about strength, speed or the card. Models go to <out>/models, never to models/.
#     smoke.sh <out-dir>       then   smoke_check.py <out-dir>/models/rb_batchlong_smoke
set -u
OUT=${1:?usage: smoke.sh <out-dir>}
MAIN=/home/goodlad/dev/gen3ai
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
S=/home/goodlad/.cache/gen3ai/cool_smoke            # COOL's smoke: its pin checkout (Rust core built) and its parent, read only
PIN=$S/pin_9e97cad5
PY=/home/goodlad/miniconda3/envs/gen3ai_torch28/bin/python3
[ "$(git -C "$PIN" rev-parse HEAD)" = 9e97cad5709da21a1f9d4d8846096c87eb17b1d0 ] || { echo "HOLD: $PIN is not at the pin"; exit 5; }
[ -z "$(git -C "$PIN" status --porcelain --untracked-files=no)" ] || { echo "HOLD: $PIN has modified files"; exit 5; }
mkdir -p "$OUT/models" && [ ! -e "$OUT/models/rb_batchlong_smoke" ] || { echo "HOLD: $OUT is unusable or holds a run"; exit 5; }
CPUS=$(PYTHONPATH=$MAIN/src "$PY" -m utils.core_split agent-cpus) || exit 5
cd "$PIN" || exit 5
env CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="$PIN/src" GEN3AI_MODELS_DIR="$OUT/models" \
  nice -n 19 taskset -c "$CPUS" "$MAIN/scripts/ops/mem_cap.sh" --max-s 590 8 \
  "$PY" "$HERE/../cool_2026-12-22/smoke_entry.py" --model "$S/models/rb_coolsmoke_parent/final_model.zip" --debug --steps 32000 \
  --checkpoint-every-steps 8000 --seed 9002 --trunk-precision fp32 --ent-coef 0 --magnet-kl-coef 0.05 --magnet-refresh-steps 10000 \
  --rollout-target-samples 8192 --grad-accum-steps 4 --run-name rb_batchlong_smoke --run-dir "$OUT/models/rb_batchlong_smoke" \
  > "$OUT/smoke.log" 2>&1 < /dev/null
RC=$?; echo "smoke exit $RC"; exit $RC
