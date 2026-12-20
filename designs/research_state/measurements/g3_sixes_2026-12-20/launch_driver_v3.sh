#!/usr/bin/env bash
# G3 SIXES: the launch driver, v3 (PREREG Amendment T3, 2026-12-20) = launch_driver_v2.sh (Amendment T1) with ONE
# change: the boundary step's thin also drops the ended fork's snapshots/ pool (--drop-snapshots), on the
# orchestrator's second disk ruling. v2 was stopped while it was still waiting for v1 and had launched nothing. It
# replaces launch_driver.sh for every launch after fork 1's; the BOUNDARY STEP runs after a fork has ended and
# before the next one launches.
#
#   launch_driver_v3.sh run <lease token file> [<v1 driver pid>]   from a nice-0 shell, detached, the card visible
#   launch_driver_v3.sh boundary N                                 the boundary step of fork N alone (1, 2 or 3)
#
# `run`. If a v1 pid is given, v2 first waits for that driver to exit (it never signals it); fork 1 must then show
# v1's own END line with launcher exit 0 and a final at the target. Then, for N = 1, 2, 3 in order: a fork that
# holds its final at the target is not launched; otherwise the launch is v1's, unchanged (the dry run must exit 0
# and print the registered lines; detached from any timeout; exit 0 and a final at the target, else HOLD). After
# fork 1 and fork 2 have ended, and before the next launch, the boundary step runs; a HOLD there launches nothing.
#
# THE BOUNDARY STEP of fork N (the orchestrator's ruling of 2026-12-20, the owner's 12-07 cleanup grant):
#   1. §5.3's guard that needs the files a thin removes: the newest checkpoint is within 98,304 steps of the final;
#   2. the sha256 of final_model.zip, final_model.magnet.pt, model_config.json and metadata.json are RECORDED;
#   3. the grooming tool's own plan (`python -m main.ops.archive_grooming.dryrun --thin-run <run> --drop-snapshots`,
#      no --apply);
#      a refusal there thins nothing and is not a HOLD (the launcher's disk guard still decides the next launch);
#   4. the same command with --apply: the 10M nodes and the final are kept, a thinned checkpoint's magnet sidecar
#      goes with it, and the fork's snapshots/ pool is dropped whole (the tool keeps a pool a run forks or a record
#      names); traces, tb, best_model and every other file are untouched;
#   5. the four files are hashed again: ANY difference is a HOLD;
#   6. the fork's own compile_cache/ directory (a cache) is removed.
# Nothing outside models/rb_g3_sixes_s738N is ever touched. $G3_MODELS / $G3_W / $G3_THIN_LOG exist for the
# rehearsal of the boundary step on a stand-in run dir (never set at a launch).
set -u
MAIN=/home/goodlad/dev/gen3ai
PY=/home/goodlad/miniconda3/envs/gen3ai_torch28/bin/python3
REG=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
MODELS=${G3_MODELS:-$MAIN/models}
W=${G3_W:-/home/goodlad/gen3ai_archive/g3_sixes}
THIN_LOG=${G3_THIN_LOG:-/home/goodlad/gen3ai_archive/retention_thin}
PIN=3b5f47b7976f497ecd55688acf415cae66570c78
TARGET=480000170
HARD_STOP_S=68400            # 19.0 GPU-h of launcher wall over the three forks: no further fork starts past it
KEPT="final_model.zip final_model.magnet.pt model_config.json metadata.json"
mkdir -p "$W"
say() { printf '%s G3W3: %s\n' "$(date '+%F %T')" "$*" >> "$W/driver.status"; }
hold() { say "HOLD: $*"; exit 1; }
step_of() { "$PY" -c 'import json,sys; print(int(json.load(open(sys.argv[1]))["num_timesteps"]))' "$1/metadata.json" 2>/dev/null || echo 0; }
ended() { [ -f "$1/final_model.zip" ] && [ "$(step_of "$1")" -ge "$TARGET" ]; }
hashes() { ( cd "$1" && sha256sum $KEPT ); }

boundary() {
  local N=$1 RUN="$MODELS/rb_g3_sixes_s738$1" B="$W/boundary_s738$1" newest fin rc
  case "$RUN" in "$MODELS"/rb_g3_sixes_s738[123]) ;; *) hold "boundary $N: $RUN is not a G3 fork's run dir";; esac
  [ -e "$B.done" ] && { say "BOUNDARY s738$N: already done ($(head -1 "$B.done"))"; return 0; }
  ended "$RUN" || hold "boundary s738$N: $RUN holds no final at the target"
  fin=$(step_of "$RUN")
  newest=$(ls "$RUN/checkpoints" | sed -n 's/^checkpoint_\([0-9]*\)_steps\.zip$/\1/p' | sort -n | tail -1)
  [ -n "$newest" ] && [ $((fin - newest)) -ge 0 ] && [ $((fin - newest)) -le 98304 ] \
    || hold "boundary s738$N: the newest checkpoint (${newest:-none}) is not within 98,304 steps of the final ($fin): a VOID guard, nothing thinned"
  hashes "$RUN" > "$B.sha_before.txt" 2>"$B.sha_before.err" || hold "boundary s738$N: a kept file is missing (see $B.sha_before.err)"
  [ "$(wc -l < "$B.sha_before.txt")" = 4 ] || hold "boundary s738$N: fewer than four kept files were hashed"
  say "BOUNDARY s738$N: final at step $fin, newest checkpoint $newest; final_model.zip sha256 $(head -1 "$B.sha_before.txt" | cut -d' ' -f1) recorded BEFORE thinning ($B.sha_before.txt)"
  ( cd "$MAIN" && CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 PYTHONPATH="$MAIN/src" "$PY" -m main.ops.archive_grooming.dryrun \
      --models-dir "$MODELS" --thin-run "$RUN" --drop-snapshots --log-dir "$THIN_LOG" ) > "$B.thin_plan.txt" 2>&1; rc=$?
  if [ "$rc" != 0 ]; then
    say "BOUNDARY s738$N: THIN-SKIPPED, the grooming tool's plan exited $rc and nothing was thinned ($(tail -1 "$B.thin_plan.txt" | cut -c1-200))"
  else
    ( cd "$MAIN" && CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 PYTHONPATH="$MAIN/src" "$PY" -m main.ops.archive_grooming.dryrun \
        --models-dir "$MODELS" --thin-run "$RUN" --drop-snapshots --log-dir "$THIN_LOG" --apply ) > "$B.thin_apply.txt" 2>&1; rc=$?
    [ "$rc" = 0 ] || hold "boundary s738$N: the grooming tool's --apply exited $rc (see $B.thin_apply.txt)"
    say "BOUNDARY s738$N: $(grep '^APPLIED' "$B.thin_apply.txt" | cut -c1-260)"
  fi
  hashes "$RUN" > "$B.sha_after.txt" 2>&1 || hold "boundary s738$N: a kept file is MISSING after the thin"
  cmp -s "$B.sha_before.txt" "$B.sha_after.txt" || hold "boundary s738$N: a kept file's sha256 CHANGED across the thin ($B.sha_before.txt against $B.sha_after.txt)"
  if [ -d "$RUN/compile_cache" ] && [ ! -L "$RUN/compile_cache" ]; then
    rm -rf -- "$RUN/compile_cache" || hold "boundary s738$N: compile_cache could not be removed"
    say "BOUNDARY s738$N: the four kept files hash as before; compile_cache removed; free disk now $(df -B1 --output=avail "$MODELS" | tail -1 | awk '{printf "%.1f", $1 / 2^30}') GiB"
  else
    say "BOUNDARY s738$N: the four kept files hash as before; no compile_cache directory; free disk now $(df -B1 --output=avail "$MODELS" | tail -1 | awk '{printf "%.1f", $1 / 2^30}') GiB"
  fi
  date '+%F %T' > "$B.done"
}

case "${1:-}" in
  boundary) case "${2:-}" in 1|2|3) boundary "$2"; exit 0;; *) echo "usage: launch_driver_v3.sh boundary 1|2|3" >&2; exit 2;; esac ;;
  run) ;;
  *) echo "usage: launch_driver_v3.sh run <lease token file> [<v1 driver pid>] | boundary N" >&2; exit 2 ;;
esac
TOKF=${2:?usage: launch_driver_v3.sh run <lease token file> [<v1 driver pid>]}
V1=${3:-}
[ -z "${G3_MODELS:-}${G3_W:-}${G3_THIN_LOG:-}" ] || hold "a rehearsal variable is set: run is never a rehearsal"
[ "$(nice)" = 0 ] || hold "this driver runs at nice $(nice); a launch needs nice 0"
[ -s "$TOKF" ] || hold "no lease token file at $TOKF"
[ "$(git -C "$MAIN" rev-parse "$PIN^{commit}" 2>/dev/null)" = "$PIN" ] || hold "the pin $PIN is not in the repository"
TC=$(cd "$MAIN" && PYTHONPATH="$MAIN/src" "$PY" -m utils.core_split trainer-cpus) || hold "no trainer cores"
say "ARMED v3: pin ${PIN:0:8}, trainer cores $TC, registration $REG${V1:+; waiting for the v1 driver (pid $V1) to exit}"
USED=0
if [ -n "$V1" ]; then
  while [ -d "/proc/$V1" ]; do sleep 20; done
  grep -q "G3W: END s7381: launcher exit 0 after" "$W/driver.status" || hold "the v1 driver is gone without its END line of fork 1 at exit 0"
  ended "$MODELS/rb_g3_sixes_s7381" || hold "the v1 driver is gone and fork 1 holds no final at the target"
  USED=$(sed -n 's/.*G3W: END s7381: launcher exit 0 after \([0-9]*\) s.*/\1/p' "$W/driver.status" | tail -1)
  case "$USED" in ''|*[!0-9]*) hold "fork 1's launcher wall cannot be read from v1's END line";; esac
  say "ADOPTED fork 1 from the v1 driver: its END line reads exit 0, $USED s of launcher wall"
  M="$MODELS/rb_g3_sixes_s7382"                 # the empty marker that made v1 stop at the boundary (Amendment T1)
  if [ -d "$M" ]; then rmdir "$M" 2>/dev/null || hold "the marker $M is not an empty directory: nothing is removed"; say "the empty marker $M is removed"; fi
fi
for N in 1 2 3; do
  RUN="$MODELS/rb_g3_sixes_s738$N"
  A=$(cat "$REG/argv_g3_s738$N.txt") || hold "no argv file for lineage $N"
  if ended "$RUN"; then
    say "SKIP s738$N: its final is at step $(step_of "$RUN")"
  else
    [ -e "$RUN" ] && hold "s738$N: $RUN exists without a final at the target (a crash resume is the orchestrator's ruling, never this driver's)"
    [ "$USED" -lt "$HARD_STOP_S" ] || hold "s738$N: $USED s of launcher wall are spent, past the hard stop of $HARD_STOP_S s"
    case "$(cd "$MAIN" && scripts/ops/gpu_lease.sh status 2>&1 | head -1)" in "LEASED: lease owner 'g3-sixes',"*) ;; *) hold "s738$N: the GPU lease is not g3-sixes'";; esac
    D="$W/launch_s738$N.dryrun.txt"
    ( cd "$MAIN" && env -u CUDA_VISIBLE_DEVICES -u GEN3AI_MODELS_DIR GEN3AI_GPU_LEASE_TOKEN_FILE="$TOKF" PYTHONPATH="$MAIN/src" "$PY" -m main.launcher --dry-run $A ) > "$D" 2>&1
    drc=$?
    [ "$drc" = 0 ] || hold "s738$N: the dry run exited $drc (see $D; a disk refusal is the orchestrator's: nothing further is deleted)"
    for want in "role        : FORK of $MAIN/models/rb_x74_swapdose_s737$N" "pin         : $PIN  (source: pin_commit)" \
                "ent_coef                 0.0 " "magnet_kl_coef           0.05 " "trunk_precision          'fp32'     (TYPED)"; do
      grep -qF -- "$want" "$D" || hold "s738$N: the dry run does not print '$want' (see $D)"
    done
    T0=$(date +%s)
    say "START s738$N: python -m main.launcher $A"
    ( cd "$MAIN" && export PYTHONPATH="$MAIN/src" GEN3AI_GPU_LEASE_TOKEN_FILE="$TOKF"; unset CUDA_VISIBLE_DEVICES GEN3AI_MODELS_DIR
      exec taskset -c "$TC" "$PY" -m main.launcher $A ) > "$W/launch_s738$N.launcher.log" 2>&1 < /dev/null
    rc=$?
    T1=$(date +%s); USED=$((USED + T1 - T0))
    say "END s738$N: launcher exit $rc after $((T1 - T0)) s (cumulative $USED s); recorded step $(step_of "$RUN")"
    [ "$rc" = 0 ] || hold "s738$N: the launcher exited $rc"
    ended "$RUN" || hold "s738$N: no final at the target"
  fi
  [ "$N" = 3 ] || boundary "$N"
done
say "G3 LAUNCHES COMPLETE: three forks ended at the target, $USED s of launcher wall"
