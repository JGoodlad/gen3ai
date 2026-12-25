#!/usr/bin/env bash
# X78: the launch driver (PREREG §7). PLAIN-1's driver (../plain1_2026-12-24/launch_driver.sh, itself COOL's) with one phase, the
# filter's own guards, the critic guard after each run, COOL's Amendment 2 (the trainer's lines are counted in the run's
# launcher_child.full.log, never in the launcher's log), and one look at the end.
#
#   launch_driver.sh run <lease token file> <lease owner>       the whole experiment, from a nice-0 shell, detached, card visible
#   launch_driver.sh resume <seed> <step> <lease token file> <lease owner>
#                                    ONE run again from its own periodic checkpoint <step> (a file name's number) to 50M: after a GPU
#                                    fault or a crash, on the orchestrator's ruling. Then `run` again
#   launch_driver.sh first-save <seed> | guards <seed>          the guards of one run alone (CPU)
#
# `run`, in order; a finished step leaves its record and is skipped, so the same command continues after a stop:
#   1. seeds 5401, 5402, 5403 fresh to 50,000,000 (argv_x78_s<seed>.txt); each: a dry run that must exit 0 and print the registered
#      lines; the launcher at nice 0 on the trainer cores in its own process group; every child start recorded and checked at once;
#      at the first 1M checkpoint the kit's check-run, the lever guard and the line counts; at 2M the pace (over 0.60 of the
#      control's early cost a step the run is stopped: the update was not even halved)
#   2. at each run's end the same guards at 50M, the final's sha256, and THE CRITIC GUARD of that run. A second failing run ends the
#      experiment as CRITIC-FAILED: nothing further trains and no game is played
#   3. the look: plan, play, decide (x78_look.py)
# HOLD = a line in $W/driver.status, exit 1, and nothing further launches. NOTHING is thinned or deleted. A run dir without a final at the
# target is never relaunched by `run`: that is `resume`'s. $X78_* exist for the rehearsal; `run` refuses when one is set.
set -u
MAIN=/home/goodlad/dev/gen3ai
PY=/home/goodlad/miniconda3/envs/gen3ai_torch28/bin/python3
REG=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
MODELS=${X78_MODELS:-$MAIN/models}
W=${X78_W:-/home/goodlad/gen3ai_archive/x78}
PIN=57f25b6fcc9cd223d7a6a6d8051a3128039f5626
ARM_TREE=/home/goodlad/dev/gen3ai-worktrees/x78_pin
PLAY_PIN=15136b61634b667bb9da5ccc6647ff9265238829
PLAY_TREE=/home/goodlad/dev/gen3ai-worktrees/b1_look_pin
SEEDS=${X78_SEEDS:-"5401 5402 5403"}      # an amendment that spends the spare edits this line and the arm file
TARGET=${X78_TARGET:-50000000}
CAP_S=70200              # 19.5 h of launcher wall in all: a run starts only if the longest run so far still fits
mkdir -p "$W"
say() { printf '%s X78W: %s\n' "$(date '+%F %T')" "$*" >> "$W/driver.status"; }
hold() { say "HOLD: $*"; exit 1; }
used() { cat "$W/used_s" 2>/dev/null || echo 0; }
longest() { cat "$W/longest_run_s" 2>/dev/null || echo 0; }
step_of() { "$PY" -c 'import json,sys; print(int(json.load(open(sys.argv[1]))["num_timesteps"]))' "$1/metadata.json" 2>/dev/null || echo 0; }
ended() { [ -f "$1/final_model.zip" ] && [ "$(step_of "$1")" -ge "$TARGET" ]; }
lane() { CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 PYTHONPATH="$MAIN/src" "$MAIN/scripts/ops/cpu_lane.sh" "$@"; }  # a guard never opens the card
clean_at() { [ "$(git -C "$1" rev-parse HEAD 2>/dev/null)" = "$2" ] && [ -z "$(git -C "$1" status --porcelain --untracked-files=no 2>/dev/null)" ]; }

starts_check() {  # <seed> <1|r>
  lane "$PY" "$REG/x78_guard.py" starts "$2" "${X78_ARGV_DIR:-$REG}/argv_x78_s$1.txt" "$W/$2_s$1.childargv.txt" "$MODELS/rb_x78_s$1"
}

run_checks() {  # <seed> <step> <log stem> <launcher log>: the kit's check-run, the lever, the counts. Prints the first problem
  local S=$1 RUN="$MODELS/rb_x78_s$1" G=$3
  ( cd "$MAIN" && lane "$PY" "$REG/x78_look.py" check-run --run "rb_x78_s$S" --step "$2" ) > "$G.check_run.json" 2> "$G.check_run.err" \
    || { echo "the kit's check-run failed (see $G.check_run.json, .err)"; return 1; }
  ( cd "$MAIN" && lane "$PY" "$REG/x78_guard.py" lever "$RUN" ) > "$G.lever.log" 2>&1 || { echo "the lever guard failed ($(grep -m1 PROBLEM "$G.lever.log"))"; return 1; }
  lane "$PY" "$REG/x78_guard.py" counts "$4" "$RUN" > "$G.counts.log" 2>&1 || { echo "the line counts are not the registered ones ($(grep -m1 PROBLEM "$G.counts.log"))"; return 1; }
}

first_save() {  # <seed> <launcher log>
  local why; why=$(run_checks "$1" 1000000 "$W/first_save_s$1" "$2") || { say "FIRST-SAVE s$1: $why"; return 1; }
  say "FIRST-SAVE s$1: check-run OK, the filter ran in every update, $(grep -m1 '^counts' "$W/first_save_s$1.counts.log")"
}

pace() {  # <seed>
  lane "$PY" "$REG/x78_guard.py" pace "$MODELS/rb_x78_s$1" > "$W/pace_s$1.log" 2>&1; local rc=$?
  say "PACE s$1: $(grep -m1 PACE "$W/pace_s$1.log")"; return $rc
}

# the watcher of one launch: every child start checked, the first save checked, the pace checked. Any FAIL stops the launcher
watch() {  # <seed> <1|r> <launcher log> <launcher pid>
  local S=$1 P=$2 log=$3 lp=$4 out="$W/$2_s$1.childargv.txt" seen=" " pid argv saved=0 paced=0 RUN="$MODELS/rb_x78_s$1"
  [ "$P" = 1 ] || { saved=1; paced=1; }
  while [ -d "/proc/$lp" ]; do
    for pid in $(sed -n 's/.*Child PID \([0-9][0-9]*\) started.*/\1/p' "$log" 2>/dev/null); do
      case "$seen" in *" $pid "*) continue;; esac
      seen="$seen$pid "
      argv=$(tr '\0' ' ' < "/proc/$pid/cmdline" 2>/dev/null)
      [ -n "$argv" ] || argv="UNCAPTURED the child was gone before its argv was read"
      printf '%s child %s: %s\n' "$(date '+%F %T')" "$pid" "$argv" >> "$out"
      if starts_check "$S" "$P" > "$W/${P}_s$S.starts.log" 2>&1; then
        say "START-CHECK s$S: child $pid is a sound start"
      else
        stop_run "$S" "$P" "$lp" "VOID START s$S: child $pid ($(grep -m1 PROBLEM "$W/${P}_s$S.starts.log"))"; return 0
      fi
    done
    if [ "$saved" = 0 ] && ls "$RUN"/checkpoints/checkpoint_*_steps.json > /dev/null 2>&1; then
      saved=1; sleep "${X78_SETTLE_S:-30}"
      first_save "$S" "$log" || { stop_run "$S" "$P" "$lp" "VOID ARM s$S"; return 0; }
    fi
    if [ "$paced" = 0 ] && [ -e "$RUN/checkpoints" ] && [ "$(ls "$RUN/checkpoints" | grep -c '\.zip$')" -ge 2 ]; then
      paced=1; pace "$S" || { stop_run "$S" "$P" "$lp" "NO SAVING s$S"; return 0; }
    fi
    sleep 5
  done
}

stop_run() {  # <seed> <1|r> <launcher pid> <why>
  say "$4; stopping the launcher's process group $3"; date '+%F %T' > "$W/$2_s$1.void"; kill -TERM -- "-$3" 2>/dev/null
}

launch() {  # <seed> <1|r> <launcher command...>: its own process group, watched to its end; sets RC
  local S=$1 P=$2 L LP f; shift 2
  L="$W/${P}_s$S.launcher.log"
  for f in "$L" "$W/${P}_s$S.childargv.txt"; do [ ! -e "$f" ] || mv "$f" "$f.before_$(date +%s)"; done
  rm -f "$W/${P}_s$S.void"
  ( exec setsid "$@" ) >> "$L" 2>&1 < /dev/null &
  LP=$!
  watch "$S" "$P" "$L" "$LP" &
  wait "$LP"; RC=$?
  wait
}

preflight() {  # what every launch needs; $TOKF and $OWNER set
  [ "$(nice)" = 0 ] || hold "this driver runs at nice $(nice); a launch needs nice 0"
  [ -s "$TOKF" ] || hold "no lease token file at $TOKF"
  [ -z "${X78_MODELS:-}${X78_W:-}${X78_SEEDS:-}${X78_SETTLE_S:-}${X78_ARGV_DIR:-}${X78_TARGET:-}" ] || hold "a rehearsal variable is set: run is never a rehearsal"
  [ "$REG" = "$MAIN/designs/research_state/measurements/x78_adv_filter_2026-12-25" ] || hold "this driver runs from $REG, not from main's committed registration"
  [ -z "$(git -C "$MAIN" status --porcelain -- "$REG" 2>/dev/null)" ] || hold "the registration directory differs from main's commit"
  [ "$(git -C "$MAIN" rev-parse "$PIN^{commit}" 2>/dev/null)" = "$PIN" ] || hold "the arm's pin $PIN is not in the repository"
  clean_at "$ARM_TREE" "$PIN" || hold "$ARM_TREE is not a clean checkout of the arm's pin"
  clean_at "$PLAY_TREE" "$PLAY_PIN" || hold "$PLAY_TREE is not a clean checkout of the play pin"
  [ ! -e "$HOME/.local/state/gen3ai/gpu_fault.json" ] || hold "the GPU-fault marker is present (TRAINING_RUN_SOP.md, GPU fault): never cleared by this driver"
  TC=$(cd "$MAIN" && PYTHONPATH="$MAIN/src" "$PY" -m utils.core_split trainer-cpus) || hold "no trainer cores"
}

leased() { case "$(cd "$MAIN" && scripts/ops/gpu_lease.sh status 2>&1 | head -1)" in "LEASED: lease owner '$OWNER',"*) return 0;; esac; return 1; }

go() {  # <seed> <1|r> <launcher args...>: dry run, launch, end checks
  local S=$1 P=$2 RUN="$MODELS/rb_x78_s$1" D="$W/$2_s$1.dryrun.txt" drc t0 rc want; shift 2
  leased || hold "s$S: the GPU lease is not $OWNER's"
  ( cd "$MAIN" && env -u CUDA_VISIBLE_DEVICES -u GEN3AI_MODELS_DIR GEN3AI_GPU_LEASE_TOKEN_FILE="$TOKF" PYTHONPATH="$MAIN/src" "$PY" -m main.launcher --dry-run "$@" ) > "$D" 2>&1
  drc=$?
  [ "$drc" = 0 ] || hold "s$S: the dry run exited $drc (see $D)"
  for want in "$PIN  (source: pin_commit)" "torch 2.8.0+cu126"; do grep -qF -- "$want" "$D" || hold "s$S: the dry run does not print '$want' (see $D)"; done
  if [ "$P" = 1 ]; then
    for want in "role        : FRESH" "every ARCH-surface key matches the production mirror" "3 of 33 RECIPE knob(s) differ from recipe.fresh" \
                "adv_filter_fraction      0.25       (TYPED)" "grad_accum_steps         8          (TYPED)" "ent_coef                 0.0125     (TYPED)" \
                "every differing knob was TYPED"; do
      grep -qF -- "$want" "$D" || hold "s$S: the dry run does not print '$want' (see $D)"
    done
  fi
  t0=$(date +%s); say "START s$S ($P): python -m main.launcher $*"
  ( cd "$MAIN" || exit 1; export PYTHONPATH="$MAIN/src" GEN3AI_GPU_LEASE_TOKEN_FILE="$TOKF"; unset CUDA_VISIBLE_DEVICES GEN3AI_MODELS_DIR
    launch "$S" "$P" taskset -c "$TC" "$PY" -m main.launcher "$@"; exit "$RC" )
  rc=$?
  t0=$(( $(date +%s) - t0 ))                 # from here: this launch's wall
  echo $(( $(used) + t0 )) > "$W/used_s"; [ "$t0" -le "$(longest)" ] || echo "$t0" > "$W/longest_run_s"
  say "END s$S ($P): launcher exit $rc after $t0 s (all launches $(used) s); recorded step $(step_of "$RUN")"
  [ ! -e "$W/${P}_s$S.void" ] || hold "s$S: a guard stopped the launch (the line above says which)"
  [ "$rc" = 0 ] || hold "s$S: the launcher exited $rc (PREREG §7.3 says which case; \`resume\` is the orchestrator's ruling)"
  ended "$RUN" || hold "s$S: no final at $TARGET"
  cp "$W/${P}_s$S.launcher.log" "$W/last_s$S.launcher.log"
  guards "$S"
}

guards() {  # <seed>: the end-of-run guards, the final's sha256, the critic guard's three numbers
  local S=$1 RUN="$MODELS/rb_x78_s$1" G="$W/end_s$1" why
  why=$(run_checks "$S" "$TARGET" "$G" "$W/last_s$S.launcher.log") || hold "s$S at $TARGET: $why"
  ( cd "$MAIN" && lane "$PY" "$REG/x78_guard.py" critic "$RUN" --json ) > "$G.critic.json" 2> "$G.critic.err" || hold "s$S: the critic guard could not be read (see $G.critic.err)"
  sha256sum "$RUN/final_model.zip" >> "$W/finals.sha256"
  say "GUARDS s$S: OK; $(critic_line "$S")"
  date '+%F %T' > "$G.done"
}

critic_line() { lane "$PY" -c 'import json,sys; sys.path.insert(0,sys.argv[1]); import x78_rule as R; r=json.load(open(sys.argv[2])); p=R.critic_problems(r); print("CRITIC %s: raw ECE %.4f, recalibrated ECE %.4f, recalibrated skill %.4f" % ("FAIL" if p else "OK", r["raw_ece"], r["recal_ece"], r["recal_skill"]))' "$REG" "$W/end_s$1.critic.json"; }

critic_failed() {  # exit 0 when two finished runs fail the critic guard
  local S n=0
  for S in $SEEDS; do [ -f "$W/end_s$S.critic.json" ] && case "$(critic_line "$S")" in "CRITIC FAIL"*) n=$((n + 1));; esac; done
  [ "$n" -ge 2 ]
}

look() {  # plan, play, decide; sets OUTCOME
  local D="$W/look"
  if [ ! -f "$D/result/verdict.json" ]; then
    leased || hold "look: the GPU lease is not $OWNER's"
    [ -f "$D/plan.json" ] || ( cd "$MAIN" && lane "$PY" "$REG/x78_look.py" plan --out "$D" ) >> "$W/look.log" 2>&1 || hold "look: the plan was refused (see $W/look.log)"
    ( cd "$MAIN" && env -u CUDA_VISIBLE_DEVICES GEN3AI_GPU_LEASE_TOKEN_FILE="$TOKF" PYTHONPATH="$MAIN/src" "$PY" "$REG/x78_look.py" play --work "$D" --device cuda ) >> "$W/look.log" 2>&1 || hold "look: a cross was not played (see $W/look.log)"
    ( cd "$MAIN" && lane "$PY" "$REG/x78_look.py" decide --work "$D" ) >> "$W/look.log" 2>&1 || hold "look: not decided (see $W/look.log)"
  fi
  ( cd "$MAIN" && lane "$PY" "$REG/x78_look.py" recheck --work "$D" ) >> "$W/look.log" 2>&1 || hold "look: the recheck does not reproduce the verdict"
  OUTCOME=$("$PY" -c 'import json,sys; print(json.load(open(sys.argv[1]))["outcome"])' "$D/result/verdict.json")
  say "LOOK: $OUTCOME ($D/result/verdict.json)"
}

runs() {
  local S RUN
  for S in $SEEDS; do
    RUN="$MODELS/rb_x78_s$S"
    if ended "$RUN"; then
      say "SKIP s$S: its final is at step $(step_of "$RUN")"; [ -f "$W/end_s$S.done" ] || guards "$S"
    else
      [ $(( $(used) + $(longest) )) -le "$CAP_S" ] || hold "s$S: $(used) s of launcher wall are spent and a run takes $(longest) s: past the cap of $CAP_S s"
      [ ! -e "$RUN" ] || hold "s$S: $RUN exists without a final at $TARGET (\`resume\`, on the orchestrator's ruling)"
      go "$S" 1 $(cat "$REG/argv_x78_s$S.txt")
    fi
    if critic_failed; then say "X78 ENDS: CRITIC-FAILED (two runs fail the critic guard; no further run, no game)"; exit 0; fi
  done
}

main() {
  case "${1:-}" in
    first-save) first_save "${2:?seed}" "$W/1_s$2.launcher.log" || exit 1; exit 0 ;;
    guards) guards "${2:?seed}"; exit 0 ;;
    run) TOKF=${2:?lease token file}; OWNER=${3:?lease owner}; preflight ;;
    resume) local S=${2:?seed} N=${3:?checkpoint step} Z; TOKF=${4:?lease token file}; OWNER=${5:?lease owner}; preflight
      Z="$MODELS/rb_x78_s$S/checkpoints/checkpoint_${N}_steps.zip"; [ -f "$Z" ] || hold "resume s$S: no $Z"
      sha256sum "$Z" >> "$W/resumes.sha256"
      say "RESUME s$S from its own checkpoint $N to $TARGET"
      go "$S" r --restart-interval-hours 6 --pin-commit "$PIN" --model "models/rb_x78_s$S/checkpoints/checkpoint_${N}_steps.zip" --steps "$TARGET" --device cuda --log-level periodic
      say "RESUME s$S COMPLETE: \`run\` continues the experiment"; exit 0 ;;
    *) echo "usage: launch_driver.sh run <token file> <owner> | resume <seed> <step> <token file> <owner> | first-save <seed> | guards <seed>" >&2; exit 2 ;;
  esac
  say "ARMED: pin ${PIN:0:8}, trainer cores $TC, lease owner $OWNER, seeds $SEEDS, $(used) s already spent"
  runs
  look
  say "X78 COMPLETE: $OUTCOME, $(used) s of launcher wall"
}
[ "${BASH_SOURCE[0]}" = "$0" ] && { main "$@"; exit $?; }
