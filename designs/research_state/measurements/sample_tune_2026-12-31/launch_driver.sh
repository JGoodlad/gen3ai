#!/usr/bin/env bash
# SAMPLE-TUNE: the launch driver (PREREG.md §5). COOL's (../cool_2026-12-22/launch_driver.sh, with its Amendment 2), which
# launched and guarded three forks of these parents on this schedule on 2026-12-24 and 12-25. What differs: the names, the
# side training pin, the control's folder, the two team-mix flags (checked in the argv, in every start's child argv, in the
# launcher log by count, in the record, and in the run's own count of games by team), and a GO file.
#
#   launch_driver.sh run <lease token file> <lease owner>   from a nice-0 shell, detached, the card visible: THE LAUNCH
#   launch_driver.sh ready <lease token file> <lease owner> every check of `run` and the three dry runs; launches nothing
#   launch_driver.sh first-save N | curve N | guards N | boundary N     (N = 1, 2, 3; as COOL's)
#
# `run`, for N = 1, 2, 3 in order: a fork that holds its final at the target is not launched again; else the dry run must exit
# 0 and print the registered lines; the launch runs under no timeout, at nice 0 on the trainer cores, in its own process
# group; every start's child argv is recorded from the kernel and checked at once, and a VOID start stops that launcher's
# group; it must end with exit 0 and a final at the target; then the guards; then, after forks 1 and 2, the boundary step
# (the fork's own run dir thinned to its 10M nodes and final by the grooming tool, four kept files hashed before and after).
# Any failure is a HOLD: nothing further launches, nothing is deleted, nothing is resumed (§5.4: a resume is a dated
# amendment). It refuses while a GROW-1 driver or run is alive, or the GPU lease is not the caller's. $SAMP_MODELS / $SAMP_W / $SAMP_THIN_LOG / $SAMP_CTL are the rehearsal's and refuse a launch.
set -u
MAIN=/home/goodlad/dev/gen3ai
PY=/home/goodlad/miniconda3/envs/gen3ai_torch28/bin/python3
REG=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
MODELS=${SAMP_MODELS:-$MAIN/models}
W=${SAMP_W:-/home/goodlad/gen3ai_archive/sample_tune}
THIN_LOG=${SAMP_THIN_LOG:-/home/goodlad/gen3ai_archive/retention_thin}
CTL=${SAMP_CTL:-/home/goodlad/gen3ai_archive/cool/finals}
PIN=aa8e613f4585573448a9f58b4539531e8825312f         # the training pin: 9e97cad5 + the corpus commit
GUARD_PIN=9e97cad5709da21a1f9d4d8846096c87eb17b1d0   # COOL's guard asks the schedule code at its own pin (the same code)
PIN_SRC=/home/goodlad/.cache/gen3ai/h1_opp_t/pin_9e97cad5/src
TARGET=480000170
HARD_STOP_S=68400            # 19.0 GPU-h of launcher wall over the three forks: no further fork starts past it
PLAN_WAIT_S=${SAMP_PLAN_WAIT_S:-900}   # how long the boundary step re-asks the grooming tool for its plan
KEPT="final_model.zip final_model.magnet.pt model_config.json metadata.json"
mkdir -p "$W"
say() { printf '%s SAMPW: %s\n' "$(date '+%F %T')" "$*" >> "$W/driver.status"; }
hold() { say "HOLD: $*"; exit 1; }
step_of() { "$PY" -c 'import json,sys; print(int(json.load(open(sys.argv[1]))["num_timesteps"]))' "$1/metadata.json" 2>/dev/null || echo 0; }
ended() { [ -f "$1/final_model.zip" ] && [ "$(step_of "$1")" -ge "$TARGET" ]; }
hashes() { ( cd "$1" && sha256sum $KEPT ); }
lane() { CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 "$MAIN/scripts/ops/cpu_lane.sh" "$@"; }   # a guard never opens the card

# the `starts` guard on fork N's launcher log and child-argv record, as they stand: exit 0 = every start so far is sound
starts_check() {
  ( cd "$MAIN" && lane "$PY" "$REG/lever_guard.py" starts "$W/launch_s738$1.launcher.log" "$W/launch_s738$1.childargv.txt" \
      "$MODELS/rb_samp_s738$1" )
}

# every child start of the launcher $2 (log $1): its argv as the kernel holds it, appended to $3, then CHECKED (fork $4).
# A VOID start writes $W/launch_s738N.void_start and stops the launcher by its process group ($2 leads it).
watch_starts() {
  local log=$1 lp=$2 out=$3 N=$4 seen=" " pid argv
  while [ -d "/proc/$lp" ]; do
    for pid in $(sed -n 's/.*Child PID \([0-9][0-9]*\) started.*/\1/p' "$log" 2>/dev/null); do
      case "$seen" in *" $pid "*) continue;; esac
      seen="$seen$pid "
      argv=$(tr '\0' ' ' < "/proc/$pid/cmdline" 2>/dev/null)
      [ -n "$argv" ] || argv="UNCAPTURED the child was gone before its argv was read"
      printf '%s child %s: %s\n' "$(date '+%F %T')" "$pid" "$argv" >> "$out"
      if starts_check "$N" > "$W/guards_s738$N.lever_starts_live.log" 2>&1; then
        say "START-CHECK s738$N: child $pid is a sound start ($(tail -1 "$W/guards_s738$N.lever_starts_live.log" | cut -c1-120))"
      else
        say "VOID START s738$N: child $pid ($(tail -1 "$W/guards_s738$N.lever_starts_live.log" | cut -c1-300)); stopping the launcher's process group $lp"
        date '+%F %T' > "$W/launch_s738$N.void_start"
        kill -TERM -- "-$lp" 2>/dev/null || kill -TERM "$lp" 2>/dev/null
        return 0
      fi
    done
    sleep 2
  done
}

# the child's own output, every generation in order (Amendment 2): main's launcher appends the child's output to
# <run>/launcher_child.full.log across restarts (child.py `_RotatingChildLog`, open "a") and rotates it at 64 MiB to
# .1 … .7, deleting what was at .7. So the generations are read oldest first, and a .7 is a problem (a generation may be gone).
child_cat() { local g; for g in 7 6 5 4 3 2 1; do [ -f "$1.$g" ] && cat "$1.$g"; done; cat "$1"; }

# §5.3's COUNTS (never the text): prints the problems, one a line; none = the counts are as registered. Amendment 2:
# the cosine, no-handoff and controller lines are the CHILD's and are counted in the run's launcher_child.full.log
# (the launcher log relays none of them); [AdaptiveLR] = 0 is required in BOTH logs; the start, magnet, evaluation-
# regime and void-string counts stay on the launcher log. A missing or empty child log is a problem, never a zero.
count_problems() {
  local L="$W/launch_s738$1.launcher.log" C="$MODELS/rb_samp_s738$1/launcher_child.full.log"
  local starts phase2=0 adaptive=0 adaptive_l nohandoff=0 magnet mix regime s
  starts=$(grep -c 'Child PID [0-9][0-9]* started' "$L")
  if [ -s "$C" ]; then
    [ ! -e "$C.7" ] || echo "the child log has rotated to its last generation ($C.7): a generation may be deleted, so a count can be short"
    phase2=$(child_cat "$C" | grep -c -F '[TwoPhaseLR] Phase 2 (cosine)')
    adaptive=$(child_cat "$C" | grep -c -F '[AdaptiveLR]')
    nohandoff=$(child_cat "$C" | grep -c -F 'No persisted handoff_lr on resume')
  else
    echo "the child log $C is missing or empty: the cosine, no-handoff and controller counts cannot be read"
  fi
  adaptive_l=$(grep -c -F '[AdaptiveLR]' "$L")
  magnet=$(grep -c -F 'beside the entropy bonus (ent_coef 0;' "$L")
  mix=$(grep -c -F '[TEAM-MIX] smogon32_v1@ALL (32 teams, tier sha 2ab929331228) share 0.40 on the trainee side only' "$L")
  regime=$(grep -c -F '[EVAL REGIME] eval sentinels GREEDY + symmetric teams' "$L")
  [ "$adaptive_l" = 0 ] || echo "$adaptive_l '[AdaptiveLR]' line(s) in the launcher log: the KL controller adjusted the rate"
  [ "$starts" -ge 1 ] || echo "no child start in the launcher log"
  [ "$magnet" -ge "$starts" ] || echo "$magnet magnet line(s) 'beside the entropy bonus (ent_coef 0;' for $starts start(s)"
  [ "$mix" -ge "$starts" ] || echo "$mix team-mix line(s) 'smogon32_v1@ALL (32 teams, …) share 0.40 on the trainee side only' for $starts start(s)"
  [ "$regime" -ge "$starts" ] || echo "$regime '[EVAL REGIME] eval sentinels GREEDY + symmetric teams' line(s) for $starts start(s)"
  [ "$phase2" = "$starts" ] || echo "$phase2 '[TwoPhaseLR] Phase 2 (cosine)' line(s) in the child log for $starts start(s)"
  [ "$adaptive" = 0 ] || echo "$adaptive '[AdaptiveLR]' line(s) in the child log: the KL controller adjusted the rate"
  [ "$nohandoff" = 1 ] || echo "$nohandoff 'No persisted handoff_lr on resume' line(s) in the child log, not exactly one (the first start's): a restart re-seeded the cosine"
  for s in 'ent_coef   | 0.05 ' 'ent_coef   | 0.1 ' 'ent_coef   | 0.0125 ' '[ModelVersion] FATAL'; do
    [ "$(grep -c -F -- "$s" "$L")" = 0 ] || echo "a void string is in the launcher log: '$s'"
  done
  echo "counts: $starts start(s), $mix team-mix line(s), $phase2 cosine line(s) and $nohandoff no-handoff line(s) in the child log, $adaptive + $adaptive_l controller line(s) (child + launcher)" >&2
}

# guards N <first_save|final>: the record guards of fork N; a FAIL is a HOLD
guards() {
  local N=$1 when=$2 RUN="$MODELS/rb_samp_s738$1" G="$W/guards_s738$1" rc final=() probs
  [ "$when" = final ] && final=(--final)
  ( cd "$MAIN" && lane "$PY" "$REG/config_diff.py" metadata "$CTL/rb_cool_s738$N/metadata.json" "$RUN/metadata.json" ) \
      > "$G.config_diff_$when.log" 2>&1; rc=$?
  echo "exit $rc" >> "$G.config_diff_$when.log"
  [ "$rc" = 0 ] || hold "guards s738$N ($when): the config guard FAILED on the fork's record (see $G.config_diff_$when.log): a VOID, or §5.4's expected FAIL after a restart"
  ( cd "$MAIN" && lane "$PY" "$REG/lever_guard.py" record "$CTL/rb_cool_s738$N/metadata.json" "$RUN/metadata.json" \
      --pin-src "$PIN_SRC" ) > "$G.lever_record_$when.log" 2>&1; rc=$?
  echo "exit $rc" >> "$G.lever_record_$when.log"
  [ "$rc" = 0 ] || hold "guards s738$N ($when): the effective-lever guard FAILED on the fork's record (see $G.lever_record_$when.log): a VOID"
  ( cd "$MAIN" && PYTHONPATH="$MAIN/src" lane "$PY" "$REG/lever_guard.py" curve "$RUN" "${final[@]}" ) > "$G.lever_curve_$when.log" 2>&1; rc=$?
  echo "exit $rc" >> "$G.lever_curve_$when.log"
  [ "$rc" = 0 ] || hold "guards s738$N ($when): the logged learning rate is OFF the registered decay (see $G.lever_curve_$when.log): a VOID"
  ( cd "$MAIN" && lane "$PY" "$REG/lever_guard.py" teams "$RUN" ) > "$G.lever_teams_$when.log" 2>&1; rc=$?
  echo "exit $rc" >> "$G.lever_teams_$when.log"
  [ "$rc" = 0 ] || hold "guards s738$N ($when): the run's own count of games by team does not show the lever (see $G.lever_teams_$when.log): a VOID"
  starts_check "$N" > "$G.lever_starts_$when.log" 2>&1; rc=$?
  echo "exit $rc" >> "$G.lever_starts_$when.log"
  [ "$rc" = 0 ] || hold "guards s738$N ($when): a start was not handed the flags, or a restart re-seeded the cosine (see $G.lever_starts_$when.log): a VOID"
  probs=$(count_problems "$N" 2> "$G.counts_$when.log")
  [ -z "$probs" ] || hold "guards s738$N ($when): the launcher log's counts are not the registered ones: $(echo "$probs" | tr '\n' ';')"
  say "GUARDS s738$N ($when): CONFIG-DIFF OK, LEVER-GUARD OK on the record, the logged rate, the games by team and $(grep -c 'Child PID' "$W/launch_s738$N.launcher.log") start(s); $(cat "$G.counts_$when.log")"
}

curve() {
  local N=$1 RUN="$MODELS/rb_samp_s738$1" G="$W/guards_s738$1" rc
  ( cd "$MAIN" && PYTHONPATH="$MAIN/src" lane "$PY" "$REG/lever_guard.py" curve "$RUN" ) > "$G.lever_curve_wake.log" 2>&1; rc=$?
  echo "exit $rc" >> "$G.lever_curve_wake.log"
  say "CURVE s738$N: exit $rc ($(grep -E '^LEVER-GUARD' "$G.lever_curve_wake.log" | cut -c1-240))"
  return $rc
}

boundary() {
  local N=$1 RUN="$MODELS/rb_samp_s738$1" B="$W/boundary_s738$1" newest fin rc t0 tries
  case "$RUN" in "$MODELS"/rb_samp_s738[123]) ;; *) hold "boundary $N: $RUN is not a SAMPLE-TUNE fork's run dir";; esac
  [ -e "$B.done" ] && { say "BOUNDARY s738$N: already done ($(head -1 "$B.done"))"; return 0; }
  ended "$RUN" || hold "boundary s738$N: $RUN holds no final at the target"
  fin=$(step_of "$RUN")
  newest=$(ls "$RUN/checkpoints" | sed -n 's/^checkpoint_\([0-9]*\)_steps\.zip$/\1/p' | sort -n | tail -1)
  [ -n "$newest" ] && [ $((fin - newest)) -ge 0 ] && [ $((fin - newest)) -le 98304 ] \
    || hold "boundary s738$N: the newest checkpoint (${newest:-none}) is not within 98,304 steps of the final ($fin): a VOID guard, nothing thinned"
  hashes "$RUN" > "$B.sha_before.txt" 2>"$B.sha_before.err" || hold "boundary s738$N: a kept file is missing (see $B.sha_before.err)"
  [ "$(wc -l < "$B.sha_before.txt")" = 4 ] || hold "boundary s738$N: fewer than four kept files were hashed"
  say "BOUNDARY s738$N: final at step $fin, newest checkpoint $newest; final_model.zip sha256 $(head -1 "$B.sha_before.txt" | cut -d' ' -f1) recorded BEFORE thinning ($B.sha_before.txt)"
  t0=$(date +%s); tries=0
  while :; do
    tries=$((tries + 1))
    ( cd "$MAIN" && CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 PYTHONPATH="$MAIN/src" "$PY" -m main.ops.archive_grooming.dryrun \
        --models-dir "$MODELS" --thin-run "$RUN" --log-dir "$THIN_LOG" ) > "$B.thin_plan.txt" 2>&1; rc=$?
    [ "$rc" = 0 ] && break
    [ $(( $(date +%s) - t0 )) -lt "$PLAN_WAIT_S" ] || break
    sleep 20
  done
  say "BOUNDARY s738$N: the grooming tool's plan exited $rc on try $tries, $(( $(date +%s) - t0 )) s after the first"
  if [ "$rc" != 0 ]; then
    say "BOUNDARY s738$N: THIN-SKIPPED, the grooming tool's plan exited $rc and nothing was thinned ($(tail -1 "$B.thin_plan.txt" | cut -c1-200))"
  else
    ( cd "$MAIN" && CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 PYTHONPATH="$MAIN/src" "$PY" -m main.ops.archive_grooming.dryrun \
        --models-dir "$MODELS" --thin-run "$RUN" --log-dir "$THIN_LOG" --apply ) > "$B.thin_apply.txt" 2>&1; rc=$?
    [ "$rc" = 0 ] || hold "boundary s738$N: the grooming tool's --apply exited $rc (see $B.thin_apply.txt)"
    say "BOUNDARY s738$N: $(grep '^APPLIED' "$B.thin_apply.txt" | cut -c1-260)"
  fi
  hashes "$RUN" > "$B.sha_after.txt" 2>&1 || hold "boundary s738$N: a kept file is MISSING after the thin"
  cmp -s "$B.sha_before.txt" "$B.sha_after.txt" || hold "boundary s738$N: a kept file's sha256 CHANGED across the thin ($B.sha_before.txt against $B.sha_after.txt)"
  say "BOUNDARY s738$N: the four kept files hash as before; free disk now $(df -B1 --output=avail "$MODELS" | tail -1 | awk '{printf "%.1f", $1 / 2^30}') GiB"
  date '+%F %T' > "$B.done"
}

# launch N <launcher command...>: start the launcher in its OWN process group, record and check every start, wait.
# Sets RC (the launcher's exit code). The rehearsal sources this file and calls it with a stand-in launcher.
launch() {
  local N=$1; shift
  local L="$W/launch_s738$N.launcher.log" LP
  rm -f "$W/launch_s738$N.void_start"
  ( exec setsid "$@" ) > "$L" 2>&1 < /dev/null &
  LP=$!
  watch_starts "$L" "$LP" "$W/launch_s738$N.childargv.txt" "$N" &
  wait "$LP"; RC=$?
  wait
}

# GROW-1's stage B, as the process table $1 (default /proc) shows it: one line for each live GROW-1 launch driver (whatever its
# subcommand) and each live launcher or trainer of an rb_grow1* run. An argv is read element by element, so a watcher or an
# agent's shell that only QUOTES such a command is not one. This launch waits until there is none (the registration's ruling).
grow1_alive() {
  local proc=${1:-/proc} d a i
  for d in "$proc"/[0-9]*; do
    a=(); { mapfile -d '' -t a < "$d/cmdline"; } 2>/dev/null
    [ "${#a[@]}" -ge 2 ] || continue
    case "${a[0]##*/} ${a[1]}" in "bash "*grow1_2026-12-24/launch_driver.sh) echo "GROW-1's driver, pid ${d##*/} (${a[2]:-})"; continue;; esac
    for ((i = 1; i < ${#a[@]} - 1; i++)); do
      case "${a[i]}" in --run-name|--run-dir)
        case "${a[i+1]##*/}" in rb_grow1*) echo "a GROW-1 run's process, pid ${d##*/} (${a[i+1]##*/})"; break;; esac;; esac
    done
  done
}

# the whole of `run` is one function, so bash has parsed every line of it before the first launch
main() {
local n
case "${1:-}" in
  boundary|guards|curve|first-save)
    n=${2:-}
    case "$n" in 1|2|3) ;; *) echo "usage: launch_driver.sh $1 1|2|3" >&2; exit 2;; esac
    case "$1" in boundary) boundary "$n";; guards) guards "$n" final;; first-save) guards "$n" first_save;; curve) curve "$n"; exit $?;; esac
    exit 0 ;;
  run|ready) ;;
  *) echo "usage: launch_driver.sh run|ready <lease token file> <lease owner> | first-save N | curve N | guards N | boundary N" >&2; exit 2 ;;
esac
TOKF=${2:?usage: launch_driver.sh run <lease token file> <lease owner>}
OWNER=${3:?usage: launch_driver.sh run <lease token file> <lease owner>}
[ -z "${SAMP_MODELS:-}${SAMP_W:-}${SAMP_THIN_LOG:-}${SAMP_CTL:-}${SAMP_PLAN_WAIT_S:-}" ] || hold "a rehearsal variable is set: run is never a rehearsal"
[ "$(nice)" = 0 ] || hold "this driver runs at nice $(nice); a launch needs nice 0"
[ -s "$TOKF" ] || hold "no lease token file at $TOKF"
[ "$REG" = "$MAIN/designs/research_state/measurements/sample_tune_2026-12-31" ] || hold "this driver runs from $REG, not from main's committed registration"
[ -z "$(git -C "$MAIN" status --porcelain -- "$REG" 2>/dev/null)" ] || hold "the registration directory differs from main's commit"
[ "$(git -C "$MAIN" rev-parse "$PIN^{commit}" 2>/dev/null)" = "$PIN" ] || hold "the pin $PIN is not in the repository"
[ "$(git -C "$PIN_SRC/.." rev-parse HEAD 2>/dev/null)" = "$GUARD_PIN" ] || hold "no checkout of $GUARD_PIN at $PIN_SRC (the guards')"
[ ! -e "$HOME/.local/state/gen3ai/gpu_fault.json" ] || hold "the GPU-fault marker is present: a human clears it (TRAINING_RUN_SOP.md, GPU fault), never this driver"
head -1 "$REG/PREREG.md" 2>/dev/null | grep -q '^ORCHESTRATOR-GO: .' || hold "no PREREG.md whose first line is 'ORCHESTRATOR-GO: <who, when, words>': this is not registered and launches nothing"
[ "$(cd "$MAIN" && git show "$PIN:src/utils/team_corpora/smogon32_v1/teams.jsonl.gz" | sha256sum | cut -d' ' -f1)" = "$(sha256sum "$MAIN/src/utils/team_corpora/smogon32_v1/teams.jsonl.gz" 2>/dev/null | cut -d' ' -f1)" ] || hold "main does not hold the corpus the pin holds: main's launcher refuses --team-mix until it is landed"
G1B=$(grow1_alive | head -1)
[ -z "$G1B" ] || hold "GROW-1's stage B has not ended: $G1B. This launch waits for it to end and release the card"
grep -q ' 0 bad$' <( cd "$MAIN" && CUDA_VISIBLE_DEVICES="" "$PY" "$REG/make_files.py" check-parents 2>&1 ) || hold "a parent or a control file does not hash to the registered sha256 (make_files.py check-parents)"
TC=$(cd "$MAIN" && PYTHONPATH="$MAIN/src" "$PY" -m utils.core_split trainer-cpus) || hold "no trainer cores"
say "ARMED: pin ${PIN:0:8}, trainer cores $TC, lease owner $OWNER, registration $REG"
USED=0
for N in 1 2 3; do
  RUN="$MODELS/rb_samp_s738$N"
  A=$(cat "$REG/argv_samp_s738$N.txt") || hold "no argv file for lineage $N"
  if ended "$RUN"; then
    say "SKIP s738$N: its final is at step $(step_of "$RUN")"
  else
    [ -e "$RUN" ] && hold "s738$N: $RUN exists without a final at the target (a resume is §5.4's dated amendment and the orchestrator's ruling, never this driver's)"
    [ "$USED" -lt "$HARD_STOP_S" ] || hold "s738$N: $USED s of launcher wall are spent, past the hard stop of $HARD_STOP_S s"
    case "$(cd "$MAIN" && scripts/ops/gpu_lease.sh status 2>&1 | head -1)" in "LEASED: lease owner '$OWNER',"*) ;; *) hold "s738$N: the GPU lease is not $OWNER's";; esac
    D="$W/launch_s738$N.dryrun.txt"
    ( cd "$MAIN" && env -u CUDA_VISIBLE_DEVICES -u GEN3AI_MODELS_DIR GEN3AI_GPU_LEASE_TOKEN_FILE="$TOKF" PYTHONPATH="$MAIN/src" "$PY" -m main.launcher --dry-run $A ) > "$D" 2>&1
    drc=$?
    [ "$drc" = 0 ] || hold "s738$N: the dry run exited $drc (see $D; a disk refusal is the orchestrator's: nothing is deleted)"
    for want in "role        : FORK of $MAIN/models/rb_x74_swapdose_s737$N" "pin         : $PIN  (source: pin_commit)" \
                "recipe      : 41 untyped recipe knob(s) / run flag(s) restored from the PARENT's record" \
                "anneal_lr_start_steps    460000000  (TYPED)" \
                "ent_coef                 0.0 " "magnet_kl_coef           0.05 " "trunk_precision          'fp32'     (TYPED)"; do
      grep -qF -- "$want" "$D" || hold "s738$N: the dry run does not print '$want' (see $D)"
    done
    grep -qF -- "anneal_lr_start_steps=" "$D" && hold "s738$N: the dry run lists anneal_lr_start_steps among the RESTORED knobs: the typed flag is not reaching the child (see $D)"
    [ "$1" = ready ] && { say "READY s738$N: the dry run exits 0 and prints the registered lines"; continue; }
    T0=$(date +%s)
    say "START s738$N: python -m main.launcher $A"
    ( cd "$MAIN" || exit 1; export PYTHONPATH="$MAIN/src" GEN3AI_GPU_LEASE_TOKEN_FILE="$TOKF"; unset CUDA_VISIBLE_DEVICES GEN3AI_MODELS_DIR
      launch "$N" taskset -c "$TC" "$PY" -m main.launcher $A; exit "$RC" )
    rc=$?
    T1=$(date +%s); USED=$((USED + T1 - T0))
    say "END s738$N: launcher exit $rc after $((T1 - T0)) s (cumulative $USED s); recorded step $(step_of "$RUN")"
    [ ! -e "$W/launch_s738$N.void_start" ] || hold "s738$N: a VOID start stopped the launch (see $W/guards_s738$N.lever_starts_live.log): the fork is VOID"
    [ "$rc" = 0 ] || hold "s738$N: the launcher exited $rc"
    ended "$RUN" || hold "s738$N: no final at the target"
  fi
  [ "$1" = ready ] && continue
  guards "$N" final
  [ "$N" = 3 ] || boundary "$N"
done
[ "$1" = ready ] && { say "READY: every check of run holds; nothing was launched"; echo READY; return 0; }
say "SAMPLE-TUNE LAUNCHES COMPLETE: three forks ended at the target, $USED s of launcher wall"
}
[ "${BASH_SOURCE[0]}" = "$0" ] && { main "$@"; exit $?; }
