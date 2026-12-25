#!/usr/bin/env bash
# launch_driver.sh's ORDER of work, and its watcher on stand-in launchers:  driver_flow_rehearsal.sh <scratch dir>  > driver_flow_rehearsal.log
# Part 1, faked: the preflight, the lease, the dry run (the committed dryrun_x78.txt, exit 0), the launch (writes a final at the
# target), the end checks (the critic's three numbers are given), the look. Real: order, skips, the registered dry-run lines, the wall
# cap, the critic stop, the HOLDs. Part 2: the real `launch` and watcher around a child whose argv is given (no training).
set -u
S=$1; HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd); REAL=/home/goodlad/miniconda3/envs/gen3ai_torch28/bin/python3
scenario() {  # <name> <look outcome> <seconds a run> <raw ECE of 5401 5402 5403> [again]
  local D=$S/$1; rm -rf "$D"; mkdir -p "$D/models" "$D/w"
  ( export X78_MODELS=$D/models X78_W=$D/w CLK=$D/clock; . "$HERE/launch_driver.sh"
    printf '#!/bin/bash\ncase "$*" in *--dry-run*) cat %s; exit 0;; esac\nexec %s "$@"\n' "$HERE/dryrun_x78.txt" "$REAL" > "$D/py"; chmod +x "$D/py"; PY=$D/py
    lane() { "$@"; }
    preflight() { TC=0; }; leased() { return 0; }; OUT=$2 LEG=$3; read -r -a E <<< "$4"
    date() { [ "${1:-}" = +%s ] && { cat "$CLK" 2>/dev/null || echo 0; } || command date "$@"; }
    launch() { local s=$1; shift 2; mkdir -p "$MODELS/rb_x78_s$s/checkpoints"; echo log > "$W/1_s$s.launcher.log"
               echo x > "$MODELS/rb_x78_s$s/final_model.zip"; echo "{\"num_timesteps\": 50000040}" > "$MODELS/rb_x78_s$s/metadata.json"
               echo $(( $(cat "$CLK" 2>/dev/null || echo 0) + LEG )) > "$CLK"; RC=0; }
    guards() { echo "{\"run\": \"s$1\", \"raw_ece\": ${E[$(( $1 - 5401 ))]}, \"recal_ece\": 0.004, \"recal_skill\": 0.29}" > "$W/end_s$1.critic.json"
               echo ok > "$W/end_s$1.done"; say "GUARDS s$1: faked; $(critic_line "$1")"; }
    look() { OUTCOME=$OUT; say "LOOK: $OUTCOME"; }
    main run tok own ); echo "== $1: exit $?"; grep -v 'START s' "$D/w/driver.status" | cut -d' ' -f3- | cut -c1-200
  if [ "${5:-}" = again ]; then
    echo "-- the same command again"; rm -f "$D/w/driver.status"
    ( export X78_MODELS=$D/models X78_W=$D/w; . "$HERE/launch_driver.sh"; lane() { "$@"; }; preflight() { TC=0; }; look() { OUTCOME=FASTER; }
      main run tok own ); cut -d' ' -f3- "$D/w/driver.status" | cut -c1-200
  fi
}
scenario whole FASTER 19000 "0.02 0.02 0.02" again
scenario one_critic_fail NOT-SEPARATED 19000 "0.12 0.03 0.03"
scenario two_critic_fails x 19000 "0.12 0.13 0.03"
scenario too_slow x 30000 "0.02 0.02 0.02"
echo "== part 2: the watcher"
rm -rf "$S/watch"; mkdir -p "$S/watch/models/rb_x78_s5402/checkpoints" "$S/watch/w"
( export X78_MODELS=$S/watch/models X78_W=$S/watch/w; . "$HERE/launch_driver.sh"; lane() { "$@"; }; R=$MODELS/rb_x78_s5402
  fake() {  # <what> <1|r> <child argv...>: a stand-in launcher with one child of the given argv, alive for 12 s
    local what=$1 p=$2; shift 2
    launch 5402 "$p" bash -c 'python3 -c "import time; time.sleep(12)" "$@" & echo "Child PID $! started"; wait' _ "$@"
    say "$what: exit $RC, stopped $([ -e "$W/${p}_s5402.void" ] && echo YES || echo no)"; }
  T=$(sed 's/--restart-interval-hours 6 --pin-commit [0-9a-f]* //' "$HERE/argv_x78_s5402.txt")
  fake "the registered start" 1 $T
  fake "a start without the filter" 1 ${T/--adv-filter-fraction 0.25 /}
  fake "a resume by ruling from its own checkpoint" r --model "$R/checkpoints/checkpoint_7000000_steps.zip" --steps 50000000
  fake "a restart at the parent's accumulation" r --model "$R/checkpoints/checkpoint_7000000_steps.zip" --grad-accum-steps 32 --steps 50000000
  fake "a restart from the crash save" r --model "$R/final_model_exception.zip" --steps 50000000 )
sed "s#$S#<scratch>#g" "$S/watch/w/driver.status" | cut -d' ' -f3- | sed 's/child [0-9]*/child N/; s/group [0-9]*/group N/' | cut -c1-230
echo "FLOW-REHEARSAL ENDED"
