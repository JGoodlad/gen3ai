#!/usr/bin/env bash
# SAMPLE-TUNE, Amendment 1 (AMENDMENT.md): bring the launches back after a reboot. It sources the registration's launch driver
# (../sample_tune_2026-12-31/launch_driver.sh, unchanged) and uses its functions; what it adds is the resume of ONE half-finished
# fork and the guards' reading across a restart.
#
#   resume.sh plan                                  look only: each fork's state, the save a resume would use, the exact command
#   resume.sh go     <lease token file> <owner>     THE ONE COMMAND after a reboot: resume the half-finished fork, its guards and
#                                                   boundary step, then the driver's own `run` for the forks that are left
#   resume.sh resume <N> <token file> <owner> [<step>]   that fork alone (from its save at <step>; default its newest sound save)
#   resume.sh ready  <token file> <owner>           every check of `go` and the resume's dry run; launches nothing
#   resume.sh first-save N | curve N | guards N | boundary N     the driver's, reading a resumed fork's logs as one
#   resume.sh set-aside N                           a fork that died with NO sound save: its run dir and logs are moved (never deleted)
#                                                   to $W/set_aside/, and the driver's `run` then launches it again from its parent
#
# `go` and `resume` run from a nice-0 shell, detached, the card visible, as the driver's `run` does. Any failure is a HOLD.
set -u
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
source "$HERE/../sample_tune_2026-12-31/launch_driver.sh"
T=$HERE/resume_tools.py
tools() { ( cd "$MAIN" && PYTHONPATH="$MAIN/src" lane "$PY" "$T" "$@" ); }
run_of() { echo "$MODELS/rb_samp_s738$1"; }
half_done() { [ -e "$(run_of "$1")" ] && ! ended "$(run_of "$1")"; }
resumed() { compgen -G "$W/launch_s738$1.session*.launcher.log" > /dev/null; }
passed() { [ -e "$W/boundary_s738$1.done" ] && grep -q "SAMPW: GUARDS s738$1 (final): CONFIG-DIFF OK" "$W/driver.status"; }

# ---- the driver's two functions, re-read for a resumed fork; a fork that never restarted keeps the registered ones
eval "$(declare -f guards | sed '1s/^guards /guards_registered /')"
eval "$(declare -f starts_check | sed '1s/^starts_check /starts_check_registered /')"
starts_check() {
  resumed "$1" || { starts_check_registered "$1"; return; }
  tools combine "$W" "$1" && tools starts "$W" "$1" "$(run_of "$1")"
}
guards() {  # <N> <first_save|final>
  local N=$1 when=$2 RUN G rc what probs final=(); RUN=$(run_of "$1"); G="$W/guards_s738$1"
  if [ "$when" = final ] && passed "$N"; then say "GUARDS s738$N (final): passed before its boundary step; not read again on the thinned run dir"; return 0; fi
  resumed "$N" || { guards_registered "$N" "$when"; return; }
  [ "$when" = final ] && final=(--final)
  tools combine "$W" "$N" || hold "guards s738$N ($when): the sessions' logs could not be joined"
  for what in config_diff lever_record lever_curve lever_teams lever_starts; do
    case $what in
      config_diff)  tools config "$CTL/rb_cool_s738$N/metadata.json" "$RUN/metadata.json" ;;
      lever_record) ( cd "$MAIN" && lane "$PY" "$REG/lever_guard.py" record "$CTL/rb_cool_s738$N/metadata.json" "$RUN/metadata.json" --pin-src "$PIN_SRC" ) ;;
      lever_curve)  ( cd "$MAIN" && PYTHONPATH="$MAIN/src" lane "$PY" "$REG/lever_guard.py" curve "$RUN" "${final[@]}" ) ;;
      lever_teams)  tools teams "$W" "$N" "$RUN" ;;
      lever_starts) tools starts "$W" "$N" "$RUN" ;;
    esac > "$G.${what}_$when.log" 2>&1; rc=$?
    echo "exit $rc" >> "$G.${what}_$when.log"
    [ "$rc" = 0 ] || hold "guards s738$N ($when), a resumed fork: $what FAILED as Amendment 1 reads it (see $G.${what}_$when.log): a VOID"
  done
  probs=$(count_problems "$N" 2> "$G.counts_$when.log")
  [ -z "$probs" ] || hold "guards s738$N ($when): the logs' counts are not the registered ones: $(echo "$probs" | tr '\n' ';')"
  say "GUARDS s738$N ($when): CONFIG-DIFF OK beside the restart's own traces, LEVER-GUARD OK on the record, the logged rate, the games by team and every start of $(ls "$W"/launch_s738"$N".session*.launcher.log | wc -l) launches (Amendment 1); $(cat "$G.counts_$when.log")"
}

mine() { local p=$1; while [ "${p:-0}" -gt 1 ]; do [ "$p" != "$$" ] || return 0; p=$(cut -d' ' -f4 "/proc/$p/stat" 2>/dev/null); done; return 1; }   # this shell or a child of it
# ---- what is alive: this experiment's driver, this script's `go`/`resume`, a launcher or trainer of an rb_samp_* run (reads /proc)
samp_alive() {
  local proc=${1:-/proc} d a i
  for d in "$proc"/[0-9]*; do
    [ "${d##*/}" != "$$" ] || continue
    a=(); { mapfile -d '' -t a < "$d/cmdline"; } 2>/dev/null
    [ "${#a[@]}" -ge 2 ] || continue
    case "${a[0]##*/} ${a[1]} ${a[2]:-}" in
      "bash "*sample_tune_2026-12-31/launch_driver.sh" run"|"bash "*sample_tune_amendment_restart_2027-01-01/resume.sh" "go|"bash "*sample_tune_amendment_restart_2027-01-01/resume.sh" "resume)
        mine "${d##*/}" || echo "pid ${d##*/}: ${a[1]##*/} ${a[2]:-}"; continue;; esac
    for ((i = 1; i < ${#a[@]} - 1; i++)); do
      case "${a[i]} ${a[i+1]##*/}" in "--run-name rb_samp_s738"*|"--run-dir rb_samp_s738"*) echo "pid ${d##*/}: a process of ${a[i+1]##*/}"; break;; esac
    done
  done
}

# the driver's own pre-launch checks (they sit inside its main); `go` runs them for the resume, and the driver runs them again
preflight() {
  [ -z "${SAMP_MODELS:-}${SAMP_W:-}${SAMP_THIN_LOG:-}${SAMP_CTL:-}${SAMP_PLAN_WAIT_S:-}" ] || hold "a rehearsal variable is set: a launch is never a rehearsal"
  [ "$(nice)" = 0 ] || hold "resume: this shell runs at nice $(nice); a launch needs nice 0"
  [ -s "$TOKF" ] || hold "resume: no lease token file at $TOKF"
  local d a G1B
  for d in "$REG" "$HERE"; do
    case "$d" in "$MAIN"/designs/research_state/measurements/sample_tune_*) ;; *) hold "resume: $d is not main's committed registration";; esac
    [ -z "$(git -C "$MAIN" status --porcelain -- "$d" 2>/dev/null)" ] || hold "resume: $d differs from main's commit"
  done
  [ "$(git -C "$MAIN" rev-parse "$PIN^{commit}" 2>/dev/null)" = "$PIN" ] || hold "resume: the pin $PIN is not in the repository"
  [ "$(git -C "$PIN_SRC/.." rev-parse HEAD 2>/dev/null)" = "$GUARD_PIN" ] || hold "resume: no checkout of $GUARD_PIN at $PIN_SRC (the guards')"
  [ ! -e "$HOME/.local/state/gen3ai/gpu_fault.json" ] || hold "resume: the GPU-fault marker is present (TRAINING_RUN_SOP.md, GPU fault)"
  head -1 "$HERE/AMENDMENT.md" 2>/dev/null | grep -q '^ORCHESTRATOR-GO: .' || hold "resume: no AMENDMENT.md whose first line is 'ORCHESTRATOR-GO: <who, when, words>'"
  a=$(samp_alive | head -1); [ -z "$a" ] || hold "resume: SAMPLE-TUNE is already running ($a)"
  G1B=$(grow1_alive | head -1); [ -z "$G1B" ] || hold "resume: GROW-1 is running ($G1B)"
  leased || hold "resume: the GPU lease is not $OWNER's"
  TC=$(cd "$MAIN" && PYTHONPATH="$MAIN/src" "$PY" -m utils.core_split trainer-cpus) || hold "resume: no trainer cores"
}
leased() { case "$(cd "$MAIN" && scripts/ops/gpu_lease.sh status 2>&1 | head -1)" in "LEASED: lease owner '$OWNER',"*) return 0;; *) return 1;; esac; }

# may fork N be resumed under Amendment 1? Sets ZIP; a HOLD says why not
choose() {
  local N=$1 step=${2:-} RUN how out; RUN=$(run_of "$N")
  half_done "$N" || hold "resume s738$N: $RUN is not a half-finished fork"
  [ ! -e "$W/launch_s738$N.void_start" ] || hold "resume s738$N: its last launch was stopped for a VOID start; Amendment 1 does not cover it"
  [ ! -e "$RUN/final_model_exception.zip" ] || hold "resume s738$N: the run holds a crash save; a crash is not a planned stop, so Amendment 1 does not cover it"
  how=$(tools ended "$W" "$N" "$RUN")
  case "$how" in "exit 0"|"exit 9"|closed|"cut "*) ;; *) hold "resume s738$N: its last launch ended '$how'; Amendment 1 covers a requested stop (exit 0 or 9) and a power cut only";; esac
  out=$(tools pick "$RUN" ${step:+--step "$step"} 2> "$W/resume_s738$N.pick.log") || hold "resume s738$N: no sound save${step:+ at step $step} (see $W/resume_s738$N.pick.log; \`set-aside $N\` if it never reached one)"
  ZIP=$("$PY" -c 'import json,sys; print(json.loads(sys.argv[1])["zip"])' "$out")
}

# the resume's dry run, held to the registered lines (the fork's own, with the restart role)
dry() {  # <N> <argv>
  local N=$1 D="$W/resume_s738$1.dryrun.txt" RUN want drc; RUN=$(run_of "$1")
  ( cd "$MAIN" && env -u CUDA_VISIBLE_DEVICES -u GEN3AI_MODELS_DIR GEN3AI_GPU_LEASE_TOKEN_FILE="$TOKF" PYTHONPATH="$MAIN/src" "$PY" -m main.launcher --dry-run $2 ) > "$D" 2>&1
  drc=$?; [ "$drc" = 0 ] || hold "resume s738$N: the dry run exited $drc (see $D)"
  dry_lines "$N" "$D" || hold "resume s738$N: the dry run does not print the registered lines (see $D): $MISSING"
}
dry_lines() {  # <N> <dry run text>: MISSING = the first line that is not as registered
  local want RUN; RUN=$(run_of "$1")
  for want in "role        : RESTART of $RUN" "--model     : $ZIP" "pin         : $PIN  (source: pin_commit)" \
              "anneal_lr_start_steps    460000000  (TYPED)" "ent_coef                 0.0 " "magnet_kl_coef           0.05 " \
              "trunk_precision          'fp32'     (TYPED)"; do
    grep -qF -- "$want" "$2" || { MISSING="'$want'"; return 1; }
  done
  ! grep -qF -- "anneal_lr_start_steps=" "$2" || { MISSING="anneal_lr_start_steps among the RESTORED knobs"; return 1; }
  ! grep -qF -- "win_rate_vs_bots NO metadata" "$2" || { MISSING="the run's own opponent pool, which the launcher cannot read"; return 1; }
}

resume() {  # <N> [<step>]
  local N=$1 RUN K S A how T0 T1 rc total fork; RUN=$(run_of "$1")
  choose "$N" "${2:-}"
  how=$(tools ended "$W" "$N" "$RUN")
  case "$how" in "cut "*) say "CLOSED s738$N: its last launch left no END line (a power cut): it lived to its last write, after ${how#cut } s";; esac
  total=$(tools spent "$W"); fork=$(tools spent "$W" "$N")
  [ "$total" -lt "$HARD_STOP_S" ] || hold "resume s738$N: $total s of launcher wall are spent, past the hard stop of $HARD_STOP_S s"
  [ "$fork" -lt 25200 ] || hold "resume s738$N: this fork's launches have used $fork s, past the 7 h of PREREG §5.3"
  A=$(tools argv "$REG/argv_samp_s738$N.txt" "$ZIP") || hold "resume s738$N: no resume command"
  dry "$N" "$A"
  [ "${READY_ONLY:-0}" = 0 ] || { say "READY to resume s738$N: the dry run exits 0 and prints the registered lines: python -m main.launcher $A"; return 0; }
  # the first launch's two logs become session 1, byte for byte; the driver's two names are then the joined copies
  if ! resumed "$N"; then
    cp -p "$W/launch_s738$N.childargv.txt" "$W/launch_s738$N.session1.childargv.txt" && cp -p "$W/launch_s738$N.launcher.log" "$W/launch_s738$N.session1.launcher.log" \
      || hold "resume s738$N: the first launch's logs could not be kept"
  fi
  K=$(( $(ls "$W"/launch_s738"$N".session*.launcher.log | wc -l) + 1 ))
  S="$W/launch_s738$N.session$K"
  say "RESUME-FROM s738$N: $(tools record "$W" "$N" "$K" "$RUN" "$ZIP")" ; [ -s "$W/resume_s738$N.session$K.json" ] || hold "resume s738$N: the record of what it resumes was not written"
  sync "$W"
  T0=$(date +%s)
  say "RESUME s738$N: python -m main.launcher $A"
  say "STOP-BY s738$N: $(date -d "@$((T0 + 25200 - fork))" '+%F %T'), by hand (7 h a fork over its launches, $fork s already used)"
  fly "$N" "$S" taskset -c "$TC" "$PY" -m main.launcher $A; rc=$RC
  T1=$(date +%s)
  say "END s738$N: launcher exit $rc after $((T1 - T0)) s (cumulative $((total + T1 - T0)) s); recorded step $(step_of "$RUN")"
  [ ! -e "$W/launch_s738$N.void_start" ] || hold "s738$N: a VOID start stopped the resumed launch (see $W/guards_s738$N.lever_starts_live.log): the fork is VOID"
  [ "$rc" = 0 ] || hold "s738$N: the resumed launcher exited $rc"
  ended "$RUN" || hold "s738$N: no final at the target"
  guards "$N" final
  [ "$N" = 3 ] || boundary "$N"
}
# the driver's `launch`, writing session K's own two files (its `launch` would overwrite the first launch's log). Sets RC
fly() {  # <N> <session file stem> <launcher command...>
  local N=$1 S=$2 LP; shift 2
  ( cd "$MAIN" || exit 1; export PYTHONPATH="$MAIN/src" GEN3AI_GPU_LEASE_TOKEN_FILE="${TOKF:-}"; unset CUDA_VISIBLE_DEVICES GEN3AI_MODELS_DIR
    exec setsid "$@" ) > "$S.launcher.log" 2>&1 < /dev/null &
  LP=$!
  watch_starts "$S.launcher.log" "$LP" "$S.childargv.txt" "$N" &
  wait "$LP"; RC=$?
  wait
}

plan() {
  local N RUN how out a
  a=$(samp_alive | head -3); [ -z "$a" ] || printf 'RUNNING NOW, nothing to resume while it lives:\n%s\n' "$a"
  for N in 1 2 3; do
    RUN=$(run_of "$N")
    if ended "$RUN"; then echo "fork $N: finished at step $(step_of "$RUN")$(passed "$N" && echo ', guards and boundary step done')"; continue; fi
    [ -e "$RUN" ] || { echo "fork $N: not started; the driver's run launches it"; continue; }
    how=$(tools ended "$W" "$N" "$RUN")
    if out=$(tools pick "$RUN" 2>&1); then
      ZIP=$(printf '%s\n' "$out" | tail -1 | "$PY" -c 'import json,sys; print(json.loads(sys.stdin.read())["zip"])')
      echo "fork $N: half finished (last launch: $how). Newest sound save: $(printf '%s\n' "$out" | tail -1)"
      echo "  python -m main.launcher $(tools argv "$REG/argv_samp_s738$N.txt" "$ZIP")"
    else
      printf 'fork %s: half finished with NO SOUND SAVE (last launch: %s): set-aside %s, then go\n%s\n' "$N" "$how" "$N" "$out"
    fi
  done
  echo "launcher seconds on record: $(tools spent "$W") of $HARD_STOP_S"
}

set_aside() {
  local N=$1 RUN to how f a; RUN=$(run_of "$N")
  a=$(samp_alive | head -1); [ -z "$a" ] || hold "set-aside s738$N: SAMPLE-TUNE is running ($a)"
  half_done "$N" || hold "set-aside s738$N: $RUN is not a half-finished fork"
  ! tools pick "$RUN" > /dev/null 2>&1 || hold "set-aside s738$N: it has a sound save; resume it"
  how=$(tools ended "$W" "$N" "$RUN")
  case "$how" in "exit 0"|"exit 9"|closed|"cut "*) ;; *) hold "set-aside s738$N: its last launch ended '$how', which Amendment 1 does not cover";; esac
  case "$how" in "cut "*) say "CLOSED s738$N: its last launch left no END line (a power cut): it lived to its last write, after ${how#cut } s";; esac
  to="$W/set_aside/s738${N}_$(date +%Y%m%d_%H%M%S)"; mkdir -p "$to"
  mv -n "$RUN" "$to/" || hold "set-aside s738$N: the run dir was not moved"
  for f in "$W"/launch_s738"$N".* "$W"/resume_s738"$N".* "$W"/pre_resume_s738"$N".*; do [ ! -e "$f" ] || mv -n "$f" "$to/"; done
  say "SET-ASIDE s738$N: it died before its first sound save; run dir and logs kept in $to. The driver launches it again from its parent"
}

resume_main() {
  local c=${1:-} N; [ $# -gt 0 ] && shift
  case "$c" in
    plan) plan ;;
    first-save|curve|guards|boundary) main "$c" "$@" ;;
    set-aside) case "${1:-}" in 1|2|3) set_aside "$1" ;; *) usage ;; esac ;;
    resume) case "${1:-}" in 1|2|3) ;; *) usage ;; esac; [ $# -ge 3 ] || usage
      N=$1; TOKF=$2; OWNER=$3; preflight; resume "$N" "${4:-}" ;;
    ready|go) [ $# = 2 ] || usage
      TOKF=$1; OWNER=$2; preflight
      for N in 1 2 3; do half_done "$N" || continue; READY_ONLY=$([ "$c" = ready ] && echo 1 || echo 0) resume "$N"; done
      [ "$c" = go ] || { echo READY; return 0; }
      # the later forks are the driver's own `run`, its hard stop less what every launch before it has used
      HARD_STOP_S=$((HARD_STOP_S - $(tools spent "$W")))
      say "CONTINUE: the driver's run for the forks that are left, with $HARD_STOP_S s of the hard stop left"
      main run "$TOKF" "$OWNER" ;;
    *) usage ;;
  esac
}
usage() { sed -n '6,15p' "${BASH_SOURCE[0]}" >&2; exit 2; }
[ "${BASH_SOURCE[0]}" = "$0" ] && { resume_main "$@"; exit $?; }
