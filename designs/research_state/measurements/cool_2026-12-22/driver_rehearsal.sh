#!/usr/bin/env bash
# Rehearsal of launch_driver.sh on a STAND-IN run dir in a scratch models directory (PREREG Amendment 0):
#   driver_rehearsal.sh <this directory> <a scratch directory>  > driver_rehearsal.log
# Part 1, the guards and the boundary step (H1's rehearsal with COOL's guards): a stand-in fork run dir whose
#   checkpoints carry G3 fork 3's real sidecars with the cosine's handoff written in, whose record is the control's
#   REAL record with exactly what a COOL launch changes (guard_rehearsal.py's stand-in), and whose TensorBoard rows
#   are the registered cosine at the control's REAL row steps, logged one row late (what the smoke found).
# Part 2, the live start check: launch_driver.sh's own `launch` function run on a stand-in launcher that prints
#   `Child PID <n> started` lines for real child processes whose argv is a trainer's. (a) a first start from the
#   parent, then a restart from a periodic checkpoint whose sidecar carries the handoff: both sound, exit 0;
#   (b) a restart from final_model_exception.zip; (c) a restart from a checkpoint whose sidecar has no handoff;
#   (d) a start that was not handed --anneal-min-lr: each a VOID start that stops the stand-in launcher's process
#   group within seconds.
# CPU only; nothing under models/ or the archive is touched; no model is loaded and nothing trains.
set -u
REG=$1; S=$2
MAIN=/home/goodlad/dev/gen3ai
PY=/home/goodlad/miniconda3/envs/gen3ai_torch28/bin/python3
rm -rf "$S/standin"; mkdir -p "$S/standin/models" "$S/standin/w" "$S/standin/thinlog" "$S/standin/ctl"
RUN="$S/standin/models/rb_cool_s7381"; SRC=$MAIN/models/rb_g3_sixes_s7383
mkdir -p "$RUN/checkpoints" "$RUN/snapshots" "$RUN/tb" "$RUN/eval_traces/step_1" "$RUN/best_model"
for f in "$SRC"/checkpoints/*; do b=$(basename "$f"); case "$b" in *.json) ;; *) printf 'stand-in %s\n' "$b" > "$RUN/checkpoints/$b";; esac; done
for b in final_model.zip final_model.magnet.pt; do printf 'stand-in %s\n' "$b" > "$RUN/$b"; done
cp "$SRC/model_config.json" "$RUN/model_config.json"
for i in 1 2 3; do printf 'pool %s\n' $i > "$RUN/snapshots/snapshot_00047${i}000000.zip"; done
echo tr > "$RUN/eval_traces/step_1/x"; echo bm > "$RUN/best_model/best_model.zip"
newest=$(ls "$RUN/checkpoints" | sed -n 's/^checkpoint_\([0-9]*\)_steps\.zip$/\1/p' | sort -n | tail -1)
( cd "$MAIN" && CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 PYTHONPATH="$MAIN/src" "$MAIN/scripts/ops/cpu_lane.sh" "$PY" - "$REG" "$RUN" "$newest" "$SRC" <<'PYEOF'
import importlib.util, json, os, sys
from pathlib import Path
reg, run, newest, src = sys.argv[1], Path(sys.argv[2]), int(sys.argv[3]), Path(sys.argv[4])
def load(name):
    spec = importlib.util.spec_from_file_location(name, f"{reg}/{name}.py"); m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m); return m
GR = load("guard_rehearsal"); LG = GR.LG
ctl = GR.record("/home/goodlad/gen3ai_archive/x76_swap_dose/finals/r1/rb_x76_swapdose_s7381/metadata.json")
fork = GR.stand_in(ctl, 7381); fork["num_timesteps"] = newest + 26000
json.dump(fork, open(run / "metadata.json", "w"))
# G3 fork 3's REAL checkpoint sidecars (their config blocks only), with the cosine's handoff a COOL fork's carry
for f in sorted((src / "checkpoints").glob("*.json")):
    side = json.load(open(f)); side.pop("latest_eval", None); side["handoff_lr"] = LG.HANDOFF
    json.dump(side, open(run / "checkpoints" / f.name, "w"))
# the registered cosine at the control's REAL row steps, logged one row late, as the fork's own TensorBoard rows
lr, _a, kl = LG._own_rows("/home/goodlad/dev/gen3ai/models/rb_x76_swapdose_s7381", upto=LG.TARGET + LG.UPDATE)
steps = [s for s, _v in lr]
prev = [LG.fork_step_of(fork)] + steps[:-1]
from tensorboard.compat.proto import event_pb2, summary_pb2
from tensorboard.summary.writer.record_writer import RecordWriter
with open(run / "tb" / "events.out.tfevents.1700000000.standin.1.0", "wb") as fh:
    w = RecordWriter(fh)
    w.write(event_pb2.Event(wall_time=0.0, file_version="brain.Event:2").SerializeToString())
    for j, s in enumerate(steps):
        for tag, val in (("train/learning_rate", LG.cosine(prev[j])), ("train/lr_annealing", LG.cosine(s)),
                         ("train/approx_kl", 0.019 * LG.cosine(prev[j]) / LG.HANDOFF)):
            w.write(event_pb2.Event(wall_time=1.0 + j, step=s, summary=summary_pb2.Summary(
                value=[summary_pb2.Summary.Value(tag=tag, simple_value=val)])).SerializeToString())
print(f"stand-in: {len(steps)} logged updates at the control's real row steps, {len(list((run / 'checkpoints').glob('*.json')))} sidecars with the handoff")
PYEOF
) || { echo "the stand-in could not be built"; exit 1; }
PARENT=$MAIN/models/rb_x74_swapdose_s7371/final_model.zip
TRAINER="python trainer --seed 7381 --anneal-lr-start-steps 460000000 --anneal-min-lr 1e-06"
LOGLINES='[00:40:03] [TwoPhaseLR] No persisted handoff_lr on resume; using optimizer LR 6.98e-05 as cosine start.\n[00:40:04] [TwoPhaseLR] Phase 2 (cosine) at step 460,088,622: LR=6.98e-05\n[00:40:05] magnet KL 0.05 beside the entropy bonus (ent_coef 0; stand-in)\n[00:40:06] [EVAL REGIME] eval sentinels GREEDY + symmetric teams\n'
printf '[00:40:01] ♻️  recipe: 41 untyped knob(s) restored from the record and passed TYPED: n_envs=256  self_play=True\n[00:40:02] ✅ Child PID 4242 started\n'"$LOGLINES" > "$S/standin/w/launch_s7381.launcher.log"
printf '2026-12-30 00:40:07 child 4242: %s --model %s\n' "$TRAINER" "$PARENT" > "$S/standin/w/launch_s7381.childargv.txt"
export COOL_MODELS="$S/standin/models" COOL_W="$S/standin/w" COOL_THIN_LOG="$S/standin/thinlog"
echo "== files before: $(ls "$RUN/checkpoints" | wc -l) in checkpoints, $(ls "$RUN/snapshots" | wc -l) snapshots"
echo "== first-save 1"; bash "$REG/launch_driver.sh" first-save 1; echo "exit $?"
echo "== curve 1"; bash "$REG/launch_driver.sh" curve 1; echo "exit $?"
echo "== guards 1"; bash "$REG/launch_driver.sh" guards 1; echo "exit $?"
echo "== guards 1 with an [AdaptiveLR] line in the launcher log (must HOLD)"
printf '[01:00:00] [AdaptiveLR] approx_kl=0.0300 (stand-in)\n' >> "$S/standin/w/launch_s7381.launcher.log"
bash "$REG/launch_driver.sh" guards 1; echo "exit $?"
sed -i '$d' "$S/standin/w/launch_s7381.launcher.log"
echo "== guards 1 with a second 'No persisted handoff_lr on resume' line (must HOLD)"
printf '[01:00:00] [TwoPhaseLR] No persisted handoff_lr on resume; using optimizer LR 3.49e-05 as cosine start.\n' >> "$S/standin/w/launch_s7381.launcher.log"
bash "$REG/launch_driver.sh" guards 1; echo "exit $?"
sed -i '$d' "$S/standin/w/launch_s7381.launcher.log"
echo "== a process sits in the run dir for 25 s"; ( cd "$RUN" && exec sleep 25 ) &
SP=$!
echo "== boundary 1"; bash "$REG/launch_driver.sh" boundary 1; echo "exit $?"
wait "$SP"
echo "== boundary 1 again (a no-op)"; bash "$REG/launch_driver.sh" boundary 1; echo "exit $?"
echo "== run with a rehearsal variable set (must HOLD)"; bash "$REG/launch_driver.sh" run /dev/null nobody; echo "exit $?"
echo "== files after: $(ls "$RUN/checkpoints" | wc -l) in checkpoints ($(ls "$RUN/checkpoints" | grep -c '\.zip$') zips: $(ls "$RUN/checkpoints" | grep '\.zip$' | tr '\n' ' ')), $(ls "$RUN/snapshots" | wc -l) snapshots, tb $(ls "$RUN/tb" | wc -l), traces $(ls "$RUN/eval_traces" | wc -l), best_model $(ls "$RUN/best_model" | wc -l)"

# ---- Part 2: the live start check, on launch_driver.sh's own `launch`
# a stand-in launcher: for each --model it is given, a real child (a sleeping python with a trainer's argv), its
# `Child PID <n> started` line, the lines a start prints, then it waits for that child
cat > "$S/standin/fake_launcher.sh" <<'SHEOF'
#!/usr/bin/env bash
first=1
for model in "$@"; do
  python3 -c 'import time; time.sleep(8)' trainer --seed 7381 $COOL_FAKE_FLAGS --model "$model" &
  c=$!
  echo "[t] Child PID $c started"
  [ "$first" = 1 ] && echo "[t] [TwoPhaseLR] No persisted handoff_lr on resume; using optimizer LR 6.98e-05 as cosine start."
  echo "[t] [TwoPhaseLR] Phase 2 (cosine) at step"
  first=0
  wait "$c"
done
echo "[t] stand-in launcher: done"
SHEOF
chmod +x "$S/standin/fake_launcher.sh"
live() {    # live <label> <flags> <model...>: one stand-in launch through the driver's `launch`
  local label=$1 flags=$2; shift 2
  local RUN2="$S/standin/models/rb_cool_s7382"
  rm -rf "$S/standin/w/launch_s7382."* "$S/standin/w/guards_s7382."*
  ( export COOL_FAKE_FLAGS="$flags"; source "$REG/launch_driver.sh"; t0=$(date +%s)
    launch 2 "$S/standin/fake_launcher.sh" "$@"
    echo "== live start check, $label: stand-in launcher exit $RC after $(( $(date +%s) - t0 )) s; void marker: $([ -e "$W/launch_s7382.void_start" ] && echo PRESENT || echo none); $(grep -c 'Child PID' "$W/launch_s7382.launcher.log") start(s) logged, $(wc -l < "$W/launch_s7382.childargv.txt") argv line(s) recorded" )
}
RUN2="$S/standin/models/rb_cool_s7382"; mkdir -p "$RUN2/checkpoints"
printf 'x' > "$RUN2/checkpoints/checkpoint_470000119_steps.zip"; printf 'x' > "$RUN2/checkpoints/checkpoint_471000119_steps.zip"
printf 'x' > "$RUN2/final_model_exception.zip"
"$PY" -c 'import json,sys; json.dump({"handoff_lr": 0.0003 / 1.2 ** 8}, open(sys.argv[1], "w")); json.dump({"handoff_lr": None}, open(sys.argv[2], "w"))' \
   "$RUN2/checkpoints/checkpoint_470000119_steps.json" "$RUN2/checkpoints/checkpoint_471000119_steps.json"
P2=$MAIN/models/rb_x74_swapdose_s7372/final_model.zip
FLAGS="--anneal-lr-start-steps 460000000 --anneal-min-lr 1e-06"
live "(a) the parent, then a restart from a periodic checkpoint whose sidecar carries the handoff" "$FLAGS" "$P2" "$RUN2/checkpoints/checkpoint_470000119_steps.zip"
live "(b) the parent, then a restart from final_model_exception.zip" "$FLAGS" "$P2" "$RUN2/final_model_exception.zip" "$RUN2/checkpoints/checkpoint_470000119_steps.zip"
live "(c) the parent, then a restart from a checkpoint whose sidecar has no handoff" "$FLAGS" "$P2" "$RUN2/checkpoints/checkpoint_471000119_steps.zip" "$RUN2/checkpoints/checkpoint_470000119_steps.zip"
live "(d) a first start that was not handed --anneal-min-lr" "--anneal-lr-start-steps 460000000" "$P2" "$RUN2/checkpoints/checkpoint_470000119_steps.zip"
echo "== driver.status"; sed "s#$S/standin#<scratch>#g" "$S/standin/w/driver.status" | cut -c1-330
echo "== guard logs"; for f in "$S"/standin/w/guards_s7381.*_final.log "$S"/standin/w/guards_s7381.*first_save.log; do echo "-- $(basename "$f")"; grep -v "the pin's code on the recorded args" "$f" | tail -2 | cut -c1-300; done
