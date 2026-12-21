#!/usr/bin/env bash
# Rehearsal of launch_driver.sh's boundary and guards steps on a STAND-IN run dir in a scratch models directory.
set -u
REG=$1; S=$2
PY=/home/goodlad/miniconda3/envs/gen3ai_torch28/bin/python3
rm -rf "$S/standin"; mkdir -p "$S/standin/models" "$S/standin/w" "$S/standin/thinlog"
RUN="$S/standin/models/rb_h1_oppt_s7381"; SRC=/home/goodlad/dev/gen3ai/models/rb_g3_sixes_s7383
mkdir -p "$RUN/checkpoints" "$RUN/snapshots" "$RUN/tb" "$RUN/eval_traces/step_1" "$RUN/best_model"
for f in "$SRC"/checkpoints/*; do b=$(basename "$f"); case "$b" in *.json) cp "$f" "$RUN/checkpoints/$b";; *) printf 'stand-in %s\n' "$b" > "$RUN/checkpoints/$b";; esac; done
for b in final_model.zip final_model.magnet.pt; do printf 'stand-in %s\n' "$b" > "$RUN/$b"; done
cp "$SRC/model_config.json" "$RUN/model_config.json"
for i in 1 2 3; do printf 'pool %s\n' $i > "$RUN/snapshots/snapshot_00047${i}000000.zip"; done
echo tb > "$RUN/tb/events"; echo tr > "$RUN/eval_traces/step_1/x"; echo bm > "$RUN/best_model/best_model.zip"
newest=$(ls "$RUN/checkpoints" | sed -n 's/^checkpoint_\([0-9]*\)_steps\.zip$/\1/p' | sort -n | tail -1)
"$PY" - "$REG" "$RUN" "$newest" <<'PYEOF'
import importlib.util, json, sys
reg, run, newest = sys.argv[1], sys.argv[2], int(sys.argv[3])
spec = importlib.util.spec_from_file_location("gr", reg + "/guard_rehearsal.py"); m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
ctl = json.load(open("/home/goodlad/gen3ai_archive/x76_swap_dose/finals/r1/rb_x76_swapdose_s7381/metadata.json"))
fork = m.stand_in(ctl, 7381); fork["num_timesteps"] = newest + 26000
json.dump(fork, open(run + "/metadata.json", "w"))
PYEOF
printf '[00:40:01] ♻️  recipe: 40 untyped knob(s) restored from the record and passed TYPED: n_envs=256  self_play=True\n[00:40:02] ✅ Child PID 4242 started\n' > "$S/standin/w/launch_s7381.launcher.log"
printf '2026-12-21 00:40:07 child 4242: python trainer --seed 7381 --self-play-temp 0.5\n' > "$S/standin/w/launch_s7381.childargv.txt"
export H1_MODELS="$S/standin/models" H1_W="$S/standin/w" H1_THIN_LOG="$S/standin/thinlog"
echo "== files before: $(ls "$RUN/checkpoints" | wc -l) in checkpoints, $(ls "$RUN/snapshots" | wc -l) snapshots"
echo "== guards 1"; bash "$REG/launch_driver.sh" guards 1; echo "exit $?"
echo "== a process sits in the run dir for 25 s"; ( cd "$RUN" && exec sleep 25 ) &
SP=$!
echo "== boundary 1"; bash "$REG/launch_driver.sh" boundary 1; echo "exit $?"
wait "$SP"
echo "== boundary 1 again (a no-op)"; bash "$REG/launch_driver.sh" boundary 1; echo "exit $?"
echo "== run with a rehearsal variable set (must HOLD)"; bash "$REG/launch_driver.sh" run /dev/null; echo "exit $?"
echo "== files after: $(ls "$RUN/checkpoints" | wc -l) in checkpoints ($(ls "$RUN/checkpoints" | grep -c '\.zip$') zips: $(ls "$RUN/checkpoints" | grep '\.zip$' | tr '\n' ' ')), $(ls "$RUN/snapshots" | wc -l) snapshots, tb $(ls "$RUN/tb" | wc -l), traces $(ls "$RUN/eval_traces" | wc -l), best_model $(ls "$RUN/best_model" | wc -l)"
echo "== driver.status"; sed "s#$S/standin#<scratch>#g" "$S/standin/w/driver.status"
echo "== guard logs"; for f in "$S"/standin/w/guards_s7381.*.log; do echo "-- $(basename "$f")"; tail -2 "$f" | cut -c1-260; done
