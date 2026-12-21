#!/usr/bin/env bash
# H1 OPP-T: the launch driver (PREREG §5). G3 SIXES' third driver (../g3_sixes_2026-12-20/launch_driver_v3.sh) with
# the pin, the names and the flag changed, and with what its three incidents taught built in from the start:
#   * every start's child argv is RECORDED as the kernel holds it (the lever has no startup banner);
#   * at each fork's end the two record guards run (config_diff.py metadata, lever_guard.py record + starts): a FAIL
#     is a HOLD, nothing further launches;
#   * the boundary thin WAITS for the ended fork's own end-of-run processes to leave its run dir (G3's fork 2: the
#     grooming tool refused while the snapshot ladder still held it), and never drops a pool (disk is not short).
#
#   launch_driver.sh run <lease token file>     from a nice-0 shell, detached, the card visible
#   launch_driver.sh boundary N                 the boundary step of fork N alone (1, 2 or 3)
#   launch_driver.sh guards N                   the end-of-fork record guards of fork N alone
#
# `run`. For N = 1, 2, 3 in order: a fork that holds its final at the target is not launched; otherwise the dry run
# must exit 0 and print the registered lines (and must NOT list self_play_temp among the restored knobs); the launch
# runs detached from any timeout at nice 0 on the trainer cores; it must end with exit 0 and a final at the target,
# else HOLD. Then the record guards; then, after forks 1 and 2, the boundary step. A HOLD launches nothing further.
#
# THE BOUNDARY STEP of fork N (the owner's 12-07 cleanup grant and its 10M-bucket rule; G3's Amendment T1):
#   1. the newest checkpoint is within 98,304 steps of the final (a VOID guard that reads files a thin removes);
#   2. the sha256 of final_model.zip, final_model.magnet.pt, model_config.json and metadata.json are RECORDED;
#   3. the grooming tool's own plan (`python -m main.ops.archive_grooming.dryrun --thin-run <run>`, no --apply). The
#      tool refuses a run a process still names or holds open, and an ended fork's own end-of-run processes (its
#      snapshot ladder) do for a minute or two: while the plan is refused it is asked again every 20 s, for at most
#      15 minutes. A plan still refused then thins nothing and is not a HOLD (the launcher's disk guard decides);
#   4. the same command with --apply: the 10M nodes and the final are kept, a thinned checkpoint's magnet sidecar
#      goes with it; snapshots, traces, tb, best_model and every other file are untouched;
#   5. the four files are hashed again: ANY difference is a HOLD.
# Nothing outside models/rb_h1_oppt_s738N is ever touched. $H1_MODELS / $H1_W / $H1_THIN_LOG exist for the
# rehearsal of the boundary step on a stand-in run dir (never set at a launch).
set -u
MAIN=/home/goodlad/dev/gen3ai
PY=/home/goodlad/miniconda3/envs/gen3ai_torch28/bin/python3
REG=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
MODELS=${H1_MODELS:-$MAIN/models}
W=${H1_W:-/home/goodlad/gen3ai_archive/h1_opp_t}
THIN_LOG=${H1_THIN_LOG:-/home/goodlad/gen3ai_archive/retention_thin}
CTL=/home/goodlad/gen3ai_archive/x76_swap_dose/finals/r1
PIN=9e97cad5709da21a1f9d4d8846096c87eb17b1d0
PIN_SRC=/home/goodlad/.cache/gen3ai/h1_opp_t/pin_9e97cad5/src
OWNER=h1-opp-t
TARGET=480000170
HARD_STOP_S=68400            # 19.0 GPU-h of launcher wall over the three forks: no further fork starts past it
PLAN_WAIT_S=900             # how long the boundary step re-asks the grooming tool for its plan while it refuses
KEPT="final_model.zip final_model.magnet.pt model_config.json metadata.json"
mkdir -p "$W"
say() { printf '%s H1W: %s\n' "$(date '+%F %T')" "$*" >> "$W/driver.status"; }
hold() { say "HOLD: $*"; exit 1; }
step_of() { "$PY" -c 'import json,sys; print(int(json.load(open(sys.argv[1]))["num_timesteps"]))' "$1/metadata.json" 2>/dev/null || echo 0; }
ended() { [ -f "$1/final_model.zip" ] && [ "$(step_of "$1")" -ge "$TARGET" ]; }
hashes() { ( cd "$1" && sha256sum $KEPT ); }
# every child start of the launcher $2 (log $1): its argv as the kernel holds it, appended to $3
record_children() {
  local log=$1 lp=$2 out=$3 seen=" " pid argv
  while [ -d "/proc/$lp" ]; do
    for pid in $(sed -n 's/.*Child PID \([0-9][0-9]*\) started.*/\1/p' "$log" 2>/dev/null); do
      case "$seen" in *" $pid "*) continue;; esac
      seen="$seen$pid "
      argv=$(tr '\0' ' ' < "/proc/$pid/cmdline" 2>/dev/null)
      [ -n "$argv" ] || argv="UNCAPTURED the child was gone before its argv was read"
      printf '%s child %s: %s\n' "$(date '+%F %T')" "$pid" "$argv" >> "$out"
    done
    sleep 5
  done
}

guards() {
  local N=$1 RUN="$MODELS/rb_h1_oppt_s738$1" G="$W/guards_s738$1" rc
  ( cd "$MAIN" && CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 "$PY" "$REG/config_diff.py" metadata \
      "$CTL/rb_x76_swapdose_s738$N/metadata.json" "$RUN/metadata.json" ) > "$G.config_diff_final.log" 2>&1; rc=$?
  echo "exit $rc" >> "$G.config_diff_final.log"
  [ "$rc" = 0 ] || hold "guards s738$N: the config guard FAILED on the fork's record (see $G.config_diff_final.log): a VOID"
  ( cd "$MAIN" && CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 "$PY" "$REG/lever_guard.py" record \
      "$CTL/rb_x76_swapdose_s738$N/metadata.json" "$RUN/metadata.json" --pin-src "$PIN_SRC" ) > "$G.lever_record_final.log" 2>&1; rc=$?
  echo "exit $rc" >> "$G.lever_record_final.log"
  [ "$rc" = 0 ] || hold "guards s738$N: the effective-lever guard FAILED on the fork's record (see $G.lever_record_final.log): a VOID"
  ( cd "$MAIN" && "$PY" "$REG/lever_guard.py" starts "$W/launch_s738$N.launcher.log" "$W/launch_s738$N.childargv.txt" ) \
      > "$G.lever_starts.log" 2>&1; rc=$?
  echo "exit $rc" >> "$G.lever_starts.log"
  [ "$rc" = 0 ] || hold "guards s738$N: a start of the training process was not handed the flag (see $G.lever_starts.log): a VOID"
  say "GUARDS s738$N: CONFIG-DIFF OK, LEVER-GUARD OK on the record and on $(grep -c 'Child PID' "$W/launch_s738$N.launcher.log") start(s)"
}

boundary() {
  local N=$1 RUN="$MODELS/rb_h1_oppt_s738$1" B="$W/boundary_s738$1" newest fin rc t0 tries
  case "$RUN" in "$MODELS"/rb_h1_oppt_s738[123]) ;; *) hold "boundary $N: $RUN is not an H1 fork's run dir";; esac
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

# the whole of `run` is one function, so bash has parsed every line of it before the first launch
main() {
case "${1:-}" in
  boundary) case "${2:-}" in 1|2|3) boundary "$2"; exit 0;; *) echo "usage: launch_driver.sh boundary 1|2|3" >&2; exit 2;; esac ;;
  guards) case "${2:-}" in 1|2|3) guards "$2"; exit 0;; *) echo "usage: launch_driver.sh guards 1|2|3" >&2; exit 2;; esac ;;
  run) ;;
  *) echo "usage: launch_driver.sh run <lease token file> | boundary N | guards N" >&2; exit 2 ;;
esac
TOKF=${2:?usage: launch_driver.sh run <lease token file>}
[ -z "${H1_MODELS:-}${H1_W:-}${H1_THIN_LOG:-}" ] || hold "a rehearsal variable is set: run is never a rehearsal"
[ "$(nice)" = 0 ] || hold "this driver runs at nice $(nice); a launch needs nice 0"
[ -s "$TOKF" ] || hold "no lease token file at $TOKF"
[ "$REG" = "$MAIN/designs/research_state/measurements/h1_opp_t_2026-12-21" ] || hold "this driver runs from $REG, not from main's committed registration"
[ -z "$(git -C "$MAIN" status --porcelain -- "$REG" 2>/dev/null)" ] || hold "the registration directory differs from main's commit"
[ "$(git -C "$MAIN" rev-parse "$PIN^{commit}" 2>/dev/null)" = "$PIN" ] || hold "the pin $PIN is not in the repository"
[ "$(git -C "$PIN_SRC/.." rev-parse HEAD 2>/dev/null)" = "$PIN" ] || hold "no checkout of the pin at $PIN_SRC (the lever guard's)"
TC=$(cd "$MAIN" && PYTHONPATH="$MAIN/src" "$PY" -m utils.core_split trainer-cpus) || hold "no trainer cores"
say "ARMED: pin ${PIN:0:8}, trainer cores $TC, registration $REG"
USED=0
for N in 1 2 3; do
  RUN="$MODELS/rb_h1_oppt_s738$N"
  A=$(cat "$REG/argv_h1_s738$N.txt") || hold "no argv file for lineage $N"
  if ended "$RUN"; then
    say "SKIP s738$N: its final is at step $(step_of "$RUN")"
  else
    [ -e "$RUN" ] && hold "s738$N: $RUN exists without a final at the target (a crash resume is the orchestrator's ruling, never this driver's)"
    [ "$USED" -lt "$HARD_STOP_S" ] || hold "s738$N: $USED s of launcher wall are spent, past the hard stop of $HARD_STOP_S s"
    case "$(cd "$MAIN" && scripts/ops/gpu_lease.sh status 2>&1 | head -1)" in "LEASED: lease owner '$OWNER',"*) ;; *) hold "s738$N: the GPU lease is not $OWNER's";; esac
    D="$W/launch_s738$N.dryrun.txt"
    ( cd "$MAIN" && env -u CUDA_VISIBLE_DEVICES -u GEN3AI_MODELS_DIR GEN3AI_GPU_LEASE_TOKEN_FILE="$TOKF" PYTHONPATH="$MAIN/src" "$PY" -m main.launcher --dry-run $A ) > "$D" 2>&1
    drc=$?
    [ "$drc" = 0 ] || hold "s738$N: the dry run exited $drc (see $D; a disk refusal is the orchestrator's: nothing is deleted)"
    for want in "role        : FORK of $MAIN/models/rb_x74_swapdose_s737$N" "pin         : $PIN  (source: pin_commit)" \
                "recipe      : 40 untyped recipe knob(s) / run flag(s) restored from the PARENT's record" \
                "ent_coef                 0.0 " "magnet_kl_coef           0.05 " "trunk_precision          'fp32'     (TYPED)"; do
      grep -qF -- "$want" "$D" || hold "s738$N: the dry run does not print '$want' (see $D)"
    done
    grep -qF -- "self_play_temp=" "$D" && hold "s738$N: the dry run lists self_play_temp among the RESTORED knobs: the typed flag is not reaching the child (see $D)"
    T0=$(date +%s)
    say "START s738$N: python -m main.launcher $A"
    L="$W/launch_s738$N.launcher.log"
    ( cd "$MAIN" && export PYTHONPATH="$MAIN/src" GEN3AI_GPU_LEASE_TOKEN_FILE="$TOKF"; unset CUDA_VISIBLE_DEVICES GEN3AI_MODELS_DIR
      exec taskset -c "$TC" "$PY" -m main.launcher $A ) > "$L" 2>&1 < /dev/null &
    LP=$!
    record_children "$L" "$LP" "$W/launch_s738$N.childargv.txt" &
    wait "$LP"; rc=$?
    wait
    T1=$(date +%s); USED=$((USED + T1 - T0))
    say "END s738$N: launcher exit $rc after $((T1 - T0)) s (cumulative $USED s); recorded step $(step_of "$RUN")"
    [ "$rc" = 0 ] || hold "s738$N: the launcher exited $rc"
    ended "$RUN" || hold "s738$N: no final at the target"
  fi
  guards "$N"
  [ "$N" = 3 ] || boundary "$N"
done
say "H1 LAUNCHES COMPLETE: three forks ended at the target, $USED s of launcher wall"
}
main "$@"; exit $?
