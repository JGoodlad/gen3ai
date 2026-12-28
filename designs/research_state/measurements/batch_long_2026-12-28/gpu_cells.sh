#!/usr/bin/env bash
# BATCH-LONG's cells on the card (DRAFT §7), to run once, before any launch, by the agent that holds the GPU lease and
# only after the owner's yes: they TRAIN two to four throwaway updates of a scratch fork. NOT RUN by the draft.
#
#   GEN3AI_GPU_LEASE_TOKEN=... BATCH_LONG_APPROVED_BY="<who, when>" gpu_cells.sh <out-dir> [batch4x2 | batch4] [ctl1]
#   gpu_cells.sh --plan                   # print the cells and their commands, touch nothing
#
#   batch4x2 (default: arm B; about 20 min, up to 37 on a cold compile cache) batch4 with arm B's rate, --fork-lr 1.395e-4 --fork-lr-freeze; its KL is read too
#   batch4   (arm A; about 20 min) lineage 1's child command as the launcher would hand it, the two lever flags at
#            393,216 rows and 128, stopped after TWO real updates, in <out-dir>/models. It reads: the update-fit check's
#            demand and headroom at the new size, the card's peak in a real update, train_ms, collect_ms, the magnet's
#            pass, the process tree's host peak (mem_cap's line), K9(b) on the card.
#   ctl1     (optional; about 12 min) the same at 98,304 / 32, four updates: today's speed of the control's shape.
#            X76 and COOL already give it; run it only if batch4x2's steps/s is outside 1,000 to 1,250.
# A cell is one process of the PIN's trainer (9e97cad5) started through COOL's smoke_entry.py, because a backgrounded
# argv never names the trainer script (root rule 3). Then: gpu_cells_read.py <out-dir>. Models under <out-dir> are
# deleted by hand after the reading; nothing is written under models/.
set -u
MAIN=/home/goodlad/dev/gen3ai
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
PIN=/home/goodlad/.cache/gen3ai/cool_smoke/pin_9e97cad5          # a clean checkout of the pin with its Rust core built
PIN_SHA=9e97cad5709da21a1f9d4d8846096c87eb17b1d0
PARENT=$MAIN/models/rb_x74_swapdose_s7371/final_model.zip         # step 460,088,622; read only
PARENT_SHA=8638213219123338c61b6ad488a6e23200c2a32bf66ea548a90b1e16b0a77b18
PY=/home/goodlad/miniconda3/envs/gen3ai_torch28/bin/python3
PLAN=0; [ "${1:-}" = --plan ] && { PLAN=1; shift; set -- /nowhere "$@"; }
OUT=${1:?usage: gpu_cells.sh <out-dir> [batch4x2|batch4] [ctl1] | --plan}; shift
[ $# -gt 0 ] || set -- batch4x2
hold() { echo "HOLD: $*" >&2; exit 5; }

# the child argv the launcher handed COOL's fork 1 (cool_2026-12-22/record_training/launch_s7381.childargv.txt), its
# schedule flags dropped: --model, --steps, --rollout-target-samples, --grad-accum-steps, the name and the dir are the cell's
child() {  # child <rows> <accum> <steps> <name>
  echo --model "$PARENT" --steps "$3" --device cuda --trunk-precision fp32 --seed 7381 --run-name "$4" --run-dir "$OUT/models/$4" \
    --rollout-target-samples "$1" --grad-accum-steps "$2" --n-envs 256 --trainee-slots 1 --t2-lanes 0 --n-epochs 10 --min-lr 1e-05 \
    --weight-decay 1e-05 --clip-range 0.15 --clip-range-vf none --ent-coef 0.0 --self-play --no-overlap-collect \
    --behaviour-check warn --rust-env-refusal-budget 64 --rust-env-respawn-budget 2 --checkpoint-every-steps 1000000 \
    --eval-shard-games 25 --n-sentinels 5 --snapshot-ladder-games 100 --keep-eval-snapshots 10 --keep-eval-trace-steps 0 \
    --keep-stalls 50 --keep-crashes 10 --forensic-win-quota 5 --forensic-loss-quota 10 --forensic-draw-quota 5 \
    --value-sidecar auto --value-sidecar-fraction 0.015625 --value-sidecar-seed 0 --team-wr-tracking --adaptive-batch off \
    --adaptive-batch-target 1.0 --adaptive-batch-band 2.0 --adaptive-batch-min-accum 1 --adaptive-batch-max-accum 32 \
    --adaptive-batch-every 4 --opp-belief-moves-weight 1.0 --self-play-temp 1.0 --pfsp-scale 0.0 --team-block-episodes 1
}
args_of() {
  case "$1" in
    batch4) child 393216 128 460780000 rb_batchlong_cell_batch4 ;;   # two updates: the second starts below 460.78M
    batch4x2) echo "$(child 393216 128 460780000 rb_batchlong_cell_batch4x2) --fork-lr 1.3954082361682674e-04 --fork-lr-freeze" ;;
    ctl1)   child 98304 32 460440000 rb_batchlong_cell_ctl1 ;;       # four updates
    *) return 1 ;;
  esac
}
for c in "$@"; do args_of "$c" > /dev/null || hold "unknown cell $c"; done
if [ "$PLAN" = 1 ]; then for c in "$@"; do echo "[$c] $(args_of "$c")"; done; exit 0; fi

[ -n "${BATCH_LONG_APPROVED_BY:-}" ] || hold "no approval named (BATCH_LONG_APPROVED_BY): the owner has not said yes to this run"
[ -n "${GEN3AI_GPU_LEASE_TOKEN:-}${GEN3AI_GPU_LEASE_TOKEN_FILE:-}" ] || hold "no GPU lease token (root rule 5)"
[ "${CUDA_VISIBLE_DEVICES-unset}" != "" ] || hold "CUDA_VISIBLE_DEVICES is empty: this shell hides the card"
[ "$(nice)" -le 10 ] || hold "this shell runs at nice $(nice): start from a nice-0 shell"
[ "$(git -C "$PIN" rev-parse HEAD)" = "$PIN_SHA" ] || hold "$PIN is not at the pin"
[ -z "$(git -C "$PIN" status --porcelain --untracked-files=no)" ] || hold "$PIN has modified files"
[ "$(sha256sum "$PARENT" | cut -c1-64)" = "$PARENT_SHA" ] || hold "the parent is not the registered file"
CPUS=$(PYTHONPATH=$MAIN/src "$PY" -m utils.core_split trainer-cpus) || hold "no trainer cores"
mkdir -p "$OUT/models" || hold "cannot make $OUT"
echo "approved by: $BATCH_LONG_APPROVED_BY" >> "$OUT/queue.log"
cd "$PIN" || exit 5
for c in "$@"; do
  [ ! -e "$OUT/models/rb_batchlong_cell_$c" ] || hold "$OUT already holds $c"
  T0=$(date +%s); echo "$(date '+%F %T') START $c" | tee -a "$OUT/queue.log"
  env OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="$PIN/src" \
    GEN3AI_MODELS_DIR="$OUT/models" PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
    taskset -c "$CPUS" "$MAIN/scripts/ops/gpu_lock.sh" "$MAIN/scripts/ops/mem_cap.sh" --max-run-s 3000 44 \
    "$PY" "$HERE/../cool_2026-12-22/smoke_entry.py" $(args_of "$c") > "$OUT/$c.log" 2>&1 < /dev/null
  RC=$?; echo "$(date '+%F %T') END $c rc=$RC wall_s=$(( $(date +%s) - T0 ))" | tee -a "$OUT/queue.log"
  [ $RC -eq 0 ] || hold "$c ended with $RC (exit 3 with an update_fit.json that shows no headroom = it does not fit)"
done
