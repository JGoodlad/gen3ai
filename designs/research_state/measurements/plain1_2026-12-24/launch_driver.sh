#!/usr/bin/env bash
# PLAIN-1: the launch driver (PREREG §6, §7). COOL's driver (../cool_2026-12-22/launch_driver.sh) with three fresh runs in
# two phases and the two looks between them.
#
#   launch_driver.sh run <lease token file> <lease owner>       the whole experiment, from a nice-0 shell, detached, card visible
#   launch_driver.sh resume <seed> <step> <lease token file> <lease owner>
#                                    ONE run again from its own periodic checkpoint <step> (a file name's number), to its phase's
#                                    target: after a GPU fault or a crash, on the orchestrator's ruling. Then `run` again
#   launch_driver.sh first-save <seed> | guards <seed> <target>   the guards of one run alone (CPU)
#
# `run`, in order; a finished step leaves its record and is skipped, so the same command continues after a stop:
#   1. seeds 5301, 5302, 5303 fresh to 50,000,000 (argv_plain1_s<seed>.txt); each: a dry run that must exit 0 and print the
#      registered lines; the launcher at nice 0 on the trainer cores in its own process group; every child start recorded
#      and checked at once; at the first 1M checkpoint the kit's check-run and the weights guard; at 2M the pace
#   2. the 50M look: plan, play, decide (plain1_look.py). `STOP: BEHIND-NOT-CLOSING` ends the experiment here
#   3. on CONTINUE each run resumed in its folder from its final_model.zip to 100,000,000, then the 100M look
# HOLD = a line in $W/driver.status, exit 1, and nothing further launches. NOTHING is thinned or deleted: 100 checkpoints
# of 46 MB a run. A run dir without a final at the target is never relaunched by `run`: that is `resume`'s.
# $PLAIN1_* exist for the rehearsal; `run` refuses when one is set.
set -u
MAIN=/home/goodlad/dev/gen3ai
PY=/home/goodlad/miniconda3/envs/gen3ai_torch28/bin/python3
REG=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
MODELS=${PLAIN1_MODELS:-$MAIN/models}
W=${PLAIN1_W:-/home/goodlad/gen3ai_archive/plain1}
PIN=15136b61634b667bb9da5ccc6647ff9265238829
PIN_DIR=${PLAIN1_PIN_DIR:-/home/goodlad/dev/gen3ai-worktrees/b1_look_pin}
SEEDS=${PLAIN1_SEEDS:-"5301 5302 5303"}      # an amendment that spends the spare edits this line and the arm file
# The dry run's registered lines (Amendment 3): every launch must print WANT_ALL, a phase-1 launch WANT_P1 too. The two counts in
# WANT_P1 are computed from MAIN's designs/production_config.json, frozen until PLAIN-1 ends; phase 2 and resume check no count
WANT_ALL=("$PIN  (source: pin_commit)" "torch 2.8.0+cu126")
WANT_P1=("role        : FRESH" "27 of 42 ARCH-surface key(s) differ from production" "8 of 33 RECIPE knob(s) differ from recipe.fresh"
         "ent_coef                 0.0125     (TYPED)" "every differing knob was TYPED")
STAMP=production_config@8a9be0753ba9    # the PIN's designs/production_config.json: what every save of a run must record (Amendment 3)
CAP1_S=86400     # 24 h of launcher wall for phase 1, 47 h in all (Amendment 1): a leg starts only if the longest leg so far still fits
CAP2_S=169200
mkdir -p "$W"
say() { printf '%s PLAIN1W: %s\n' "$(date '+%F %T')" "$*" >> "$W/driver.status"; }
hold() { say "HOLD: $*"; exit 1; }
used() { cat "$W/used_s" 2>/dev/null || echo 0; }
longest() { cat "$W/longest_leg_s" 2>/dev/null || echo 0; }
step_of() { "$PY" -c 'import json,sys; print(int(json.load(open(sys.argv[1]))["num_timesteps"]))' "$1/metadata.json" 2>/dev/null || echo 0; }
ended() { [ -f "$1/final_model.zip" ] && [ "$(step_of "$1")" -ge "$2" ]; }
lane() { CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 PYTHONPATH="$MAIN/src" "$MAIN/scripts/ops/cpu_lane.sh" "$@"; }  # a guard never opens the card

stamp_problems() {  # <run dir>: nothing when the run records the pin's config as its recipe and arch source, else what differs
  "$PY" -c 'import json, sys
r, want = sys.argv[1], sys.argv[2]
m, c = json.load(open(r + "/metadata.json")), json.load(open(r + "/model_config.json"))
got = {"metadata.json cli_args.recipe_source": m.get("cli_args", {}).get("recipe_source"),
       "metadata.json cli_args.arch_source": m.get("cli_args", {}).get("arch_source"), "model_config.json arch_source": c.get("arch_source")}
print("; ".join(f"{k} is {v!r}" for k, v in got.items() if v != want))' "$1" "$STAMP" 2>&1 | tail -1
}

starts_check() {  # <seed> <phase>
  lane "$PY" "$REG/arm_guard.py" starts "$2" "${PLAIN1_ARGV_DIR:-$REG}/argv_plain1_s$1.txt" "$W/p$2_s$1.childargv.txt" "$MODELS/rb_plain1_s$1"
}

first_save() {  # <seed>: the kit's guards and the weights guard on the first checkpoint at or after 1M
  local S=$1 RUN="$MODELS/rb_plain1_s$1" G="$W/first_save_s$1" z rc
  ( cd "$MAIN" && lane "$PY" -m main.b1.fresh check-run --arm "$REG/fresh_arm_plain1.json" --run "rb_plain1_s$S" --pin-tree "$PIN_DIR" --step 1000000 ) \
    > "$G.check_run.json" 2> "$G.check_run.err"; rc=$?
  [ "$rc" = 0 ] || { say "FIRST-SAVE s$S: the kit's check-run exited $rc (see $G.check_run.json, .err)"; return 1; }
  z=$(ls "$RUN"/checkpoints/checkpoint_*_steps.zip | sort -V | head -1)
  lane "$PY" "$REG/arm_guard.py" weights "$z" > "$G.weights.log" 2>&1 || { say "FIRST-SAVE s$S: not the plain network ($(grep -m1 PROBLEM "$G.weights.log"))"; return 1; }
  z=$(stamp_problems "$RUN"); [ -z "$z" ] || { say "FIRST-SAVE s$S: not the pin's config stamp $STAMP ($z)"; return 1; }
  say "FIRST-SAVE s$S: check-run OK, stamp $STAMP, $(tail -2 "$G.weights.log" | head -1 | sed 's/.*: //')"
}

# the watcher of one launch: every child start checked, the first save checked, the pace reported. Any FAIL stops the launcher
watch() {  # <seed> <phase> <launcher log> <launcher pid>
  local S=$1 P=$2 log=$3 lp=$4 out="$W/p$2_s$1.childargv.txt" seen=" " pid argv saved=0 paced=0 RUN="$MODELS/rb_plain1_s$1"
  [ "$P" = 1 ] || { saved=1; paced=1; }
  while [ -d "/proc/$lp" ]; do
    for pid in $(sed -n 's/.*Child PID \([0-9][0-9]*\) started.*/\1/p' "$log" 2>/dev/null); do
      case "$seen" in *" $pid "*) continue;; esac
      seen="$seen$pid "
      argv=$(tr '\0' ' ' < "/proc/$pid/cmdline" 2>/dev/null)
      [ -n "$argv" ] || argv="UNCAPTURED the child was gone before its argv was read"
      printf '%s child %s: %s\n' "$(date '+%F %T')" "$pid" "$argv" >> "$out"
      if starts_check "$S" "$P" > "$W/p${P}_s$S.starts.log" 2>&1; then
        say "START-CHECK s$S: child $pid is a sound start"
      else
        say "VOID START s$S: child $pid ($(grep -m1 PROBLEM "$W/p${P}_s$S.starts.log")); stopping the launcher's process group $lp"
        date '+%F %T' > "$W/p${P}_s$S.void"; kill -TERM -- "-$lp" 2>/dev/null; return 0
      fi
    done
    if [ "$saved" = 0 ] && ls "$RUN"/checkpoints/checkpoint_*_steps.json > /dev/null 2>&1; then
      saved=1; sleep "${PLAIN1_SETTLE_S:-30}"
      first_save "$S" || { say "VOID ARM s$S: stopping the launcher's process group $lp"; date '+%F %T' > "$W/p${P}_s$S.void"
                           kill -TERM -- "-$lp" 2>/dev/null; return 0; }
    fi
    if [ "$paced" = 0 ] && [ -e "$RUN/checkpoints" ] && [ "$(ls "$RUN/checkpoints" | grep -c '\.zip$')" -ge 2 ]; then
      paced=1; say "PACE s$S: $(lane "$PY" "$REG/arm_guard.py" pace "$RUN" 2>&1 | grep -m1 PACE)"
    fi
    sleep 5
  done
}

launch() {  # <seed> <phase> <launcher command...>: its own process group, watched to its end; sets RC
  local S=$1 P=$2 L LP f; shift 2
  L="$W/p${P}_s$S.launcher.log"
  # each launch reads its OWN log and starts: an earlier launch's child PIDs in the same file would read as uncaptured starts
  for f in "$L" "$W/p${P}_s$S.childargv.txt"; do [ ! -e "$f" ] || mv "$f" "$f.before_$(date +%s)"; done
  rm -f "$W/p${P}_s$S.void"
  ( exec setsid "$@" ) >> "$L" 2>&1 < /dev/null &
  LP=$!
  watch "$S" "$P" "$L" "$LP" &
  wait "$LP"; RC=$?
  wait
}

preflight() {  # what every launch needs; $TOKF and $OWNER set
  [ "$(nice)" = 0 ] || hold "this driver runs at nice $(nice); a launch needs nice 0"
  [ -s "$TOKF" ] || hold "no lease token file at $TOKF"
  [ -z "${PLAIN1_MODELS:-}${PLAIN1_W:-}${PLAIN1_PIN_DIR:-}${PLAIN1_SEEDS:-}${PLAIN1_SETTLE_S:-}${PLAIN1_ARGV_DIR:-}" ] || hold "a rehearsal variable is set: run is never a rehearsal"
  [ "$REG" = "$MAIN/designs/research_state/measurements/plain1_2026-12-24" ] || hold "this driver runs from $REG, not from main's committed registration"
  [ -z "$(git -C "$MAIN" status --porcelain -- "$REG" 2>/dev/null)" ] || hold "the registration directory differs from main's commit"
  [ "$(git -C "$PIN_DIR" rev-parse HEAD 2>/dev/null)" = "$PIN" ] || hold "no checkout of the pin at $PIN_DIR"
  [ ! -e "$HOME/.local/state/gen3ai/gpu_fault.json" ] || hold "the GPU-fault marker is present: a human clears it, never this driver"
  [ -f "$W/PROFILE_OK" ] || hold "no $W/PROFILE_OK: the GPU profile has not licensed this size (PREREG §4; gpu_profile.py verdict writes it)"
  TC=$(cd "$MAIN" && PYTHONPATH="$MAIN/src" "$PY" -m utils.core_split trainer-cpus) || hold "no trainer cores"
}

leased() { case "$(cd "$MAIN" && scripts/ops/gpu_lease.sh status 2>&1 | head -1)" in "LEASED: lease owner '$OWNER',"*) return 0;; esac; return 1; }

go() {  # <seed> <phase> <target> <launcher args...>: dry run, launch, end checks
  local S=$1 P=$2 T=$3 RUN="$MODELS/rb_plain1_s$1" D="$W/p$2_s$1.dryrun.txt" drc t0 rc want; shift 3
  leased || hold "s$S: the GPU lease is not $OWNER's"
  ( cd "$MAIN" && env -u CUDA_VISIBLE_DEVICES -u GEN3AI_MODELS_DIR GEN3AI_GPU_LEASE_TOKEN_FILE="$TOKF" PYTHONPATH="$MAIN/src" "$PY" -m main.launcher --dry-run "$@" ) > "$D" 2>&1
  drc=$?
  [ "$drc" = 0 ] || hold "s$S: the dry run exited $drc (see $D)"
  for want in "${WANT_ALL[@]}"; do grep -qF -- "$want" "$D" || hold "s$S: the dry run does not print '$want' (see $D)"; done
  if [ "$P" = 1 ]; then
    for want in "${WANT_P1[@]}"; do grep -qF -- "$want" "$D" || hold "s$S: the dry run does not print '$want' (see $D)"; done
  fi
  t0=$(date +%s); say "START s$S phase $P: python -m main.launcher $*"
  ( cd "$MAIN" || exit 1; export PYTHONPATH="$MAIN/src" GEN3AI_GPU_LEASE_TOKEN_FILE="$TOKF"; unset CUDA_VISIBLE_DEVICES GEN3AI_MODELS_DIR
    launch "$S" "$P" taskset -c "$TC" "$PY" -m main.launcher "$@"; exit "$RC" )
  rc=$?
  t0=$(( $(date +%s) - t0 ))                 # from here: the leg's wall
  echo $(( $(used) + t0 )) > "$W/used_s"; [ "$t0" -le "$(longest)" ] || echo "$t0" > "$W/longest_leg_s"
  say "END s$S phase $P: launcher exit $rc after $t0 s (all launches $(used) s); recorded step $(step_of "$RUN")"
  [ ! -e "$W/p${P}_s$S.void" ] || hold "s$S: a VOID start or arm stopped the launch"
  [ "$rc" = 0 ] || hold "s$S: the launcher exited $rc (PREREG §6.3 says which case; \`resume\` is the orchestrator's ruling)"
  ended "$RUN" "$T" || hold "s$S: no final at $T"
  guards "$S" "$T"
}

guards() {  # <seed> <target>: the kit's guards at the phase's look step, the weights of the final
  local S=$1 T=$2 RUN="$MODELS/rb_plain1_s$1" G="$W/end_s$1_$2" z
  # Amendment 4: resume_guard.py is the kit's check-run, except its two-key rule for a RESUMED plain run (its docstring)
  ( cd "$MAIN" && lane "$PY" "$REG/resume_guard.py" check-run --run "rb_plain1_s$S" --pin-tree "$PIN_DIR" --step "$T" ) \
    > "$G.check_run.json" 2> "$G.check_run.err" || hold "s$S: the kit's check-run at $T failed (see $G.check_run.json, .err)"
  lane "$PY" "$REG/arm_guard.py" weights "$RUN/final_model.zip" > "$G.weights.log" 2>&1 || hold "s$S: the final is not the plain network (see $G.weights.log)"
  z=$(stamp_problems "$RUN"); [ -z "$z" ] || hold "s$S: not the pin's config stamp $STAMP ($z)"
  sha256sum "$RUN/final_model.zip" >> "$W/finals.sha256"
  say "GUARDS s$S at $T: OK"
}

look() {  # <50M|100M>: plan, play, decide; sets OUTCOME
  local L=$1 D="$W/look_$1"
  if [ ! -f "$D/result/verdict.json" ]; then
    leased || hold "look $L: the GPU lease is not $OWNER's"
    [ -f "$D/plan.json" ] || ( cd "$MAIN" && lane "$PY" "$REG/plain1_look.py" plan --look "$L" --out "$D" ) >> "$W/look_$L.log" 2>&1 || hold "look $L: the plan was refused (see $W/look_$L.log)"
    ( cd "$MAIN" && env -u CUDA_VISIBLE_DEVICES GEN3AI_GPU_LEASE_TOKEN_FILE="$TOKF" PYTHONPATH="$MAIN/src" "$PY" "$REG/plain1_look.py" play --work "$D" --device cuda ) >> "$W/look_$L.log" 2>&1 || hold "look $L: a cross was not played (see $W/look_$L.log)"
    ( cd "$MAIN" && lane "$PY" "$REG/plain1_look.py" decide --work "$D" ) >> "$W/look_$L.log" 2>&1 || hold "look $L: not decided (see $W/look_$L.log)"
  fi
  ( cd "$MAIN" && lane "$PY" "$REG/plain1_look.py" recheck --work "$D" ) >> "$W/look_$L.log" 2>&1 || hold "look $L: the recheck does not reproduce the verdict"
  OUTCOME=$("$PY" -c 'import json,sys; print(json.load(open(sys.argv[1]))["outcome"])' "$D/result/verdict.json")
  say "LOOK $L: $OUTCOME ($D/result/verdict.json)"
}

phase() {  # <1|2>
  local P=$1 S RUN T CAP; T=50000000; CAP=$CAP1_S; [ "$P" = 1 ] || { T=100000000; CAP=$CAP2_S; }
  for S in $SEEDS; do
    RUN="$MODELS/rb_plain1_s$S"
    if ended "$RUN" "$T"; then say "SKIP s$S phase $P: its final is at step $(step_of "$RUN")"; [ -f "$W/end_s${S}_$T.weights.log" ] || guards "$S" "$T"; continue; fi
    [ $(( $(used) + $(longest) )) -le "$CAP" ] || hold "s$S: $(used) s of launcher wall are spent and a leg takes $(longest) s: past phase $P's cap of $CAP s"
    if [ "$P" = 1 ]; then
      [ ! -e "$RUN" ] || hold "s$S: $RUN exists without a final at $T (\`resume\`, on the orchestrator's ruling)"
      go "$S" 1 "$T" $(cat "$REG/argv_plain1_s$S.txt")
    else
      ended "$RUN" 50000000 || hold "s$S: no final at 50M to resume"
      [ "$(step_of "$RUN")" -lt 50200000 ] || hold "s$S: phase 2 began and did not finish (\`resume\`, on the orchestrator's ruling)"
      go "$S" 2 "$T" --restart-interval-hours 6 --pin-commit "$PIN" --model "models/rb_plain1_s$S/final_model.zip" --steps "$T" --device cuda --log-level periodic
    fi
  done
}

main() {
  case "${1:-}" in
    first-save) first_save "${2:?seed}" || exit 1; exit 0 ;;
    guards) guards "${2:?seed}" "${3:?target}"; exit 0 ;;
    run) TOKF=${2:?lease token file}; OWNER=${3:?lease owner}; preflight ;;
    resume) local S=${2:?seed} N=${3:?checkpoint step} Z T; TOKF=${4:?lease token file}; OWNER=${5:?lease owner}; preflight
      Z="$MODELS/rb_plain1_s$S/checkpoints/checkpoint_${N}_steps.zip"; [ -f "$Z" ] || hold "resume s$S: no $Z"
      lane "$PY" "$REG/arm_guard.py" weights "$Z" > "$W/resume_s$S.weights.log" 2>&1 || hold "resume s$S: the checkpoint fails the weights guard"
      T=50000000; [ "$N" -lt 50000000 ] || T=100000000
      sha256sum "$Z" >> "$W/resumes.sha256"
      say "RESUME s$S from its own checkpoint $N to $T"
      go "$S" r "$T" --restart-interval-hours 6 --pin-commit "$PIN" --model "models/rb_plain1_s$S/checkpoints/checkpoint_${N}_steps.zip" --steps "$T" --device cuda --log-level periodic
      say "RESUME s$S COMPLETE: \`run\` continues the experiment"; exit 0 ;;
    *) echo "usage: launch_driver.sh run <token file> <owner> | resume <seed> <step> <token file> <owner> | first-save <seed> | guards <seed> <target>" >&2; exit 2 ;;
  esac
  say "ARMED: pin ${PIN:0:8}, trainer cores $TC, lease owner $OWNER, seeds $SEEDS, $(used) s already spent"
  phase 1
  look 50M
  case "$OUTCOME" in CONTINUE) ;; "STOP: BEHIND-NOT-CLOSING") say "PLAIN-1 ENDS AT 50M: $OUTCOME"; exit 0 ;; *) hold "look 50M: $OUTCOME: the orchestrator's" ;; esac
  phase 2
  look 100M
  say "PLAIN-1 COMPLETE: $OUTCOME, $(used) s of launcher wall"
}
[ "${BASH_SOURCE[0]}" = "$0" ] && { main "$@"; exit $?; }
