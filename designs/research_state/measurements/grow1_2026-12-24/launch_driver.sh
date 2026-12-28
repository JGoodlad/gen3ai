#!/usr/bin/env bash
# GROW-1: the launch driver (§3 to §8). PLAIN-1's (../plain1_2026-12-24/launch_driver.sh) with two stages that start separately.
#
#   launch_driver.sh ready   <lease token file> <lease owner>              everything stage A needs, and its three dry runs; LAUNCHES NOTHING
#   launch_driver.sh stage-a <lease token file> <lease owner>              student 1, its look, students 2 and 3, gate A, at most one more 20M
#   launch_driver.sh stage-b <lease token file> <lease owner> <go file>    refused without its OWN go file (below)
#   launch_driver.sh resume <a|a2|b|c> <1|2|3> <checkpoint step> <token file> <owner> [<go file>]    ONE run again from its own periodic
#                                    checkpoint, on the orchestrator's ruling after a HOLD; then the stage's command again
#   launch_driver.sh check  <a|a2|b|c> <1|2|3>                             the guards on a run as it stands (CPU, writes no state)
#
# From a nice-0 shell, detached, the card visible. WHAT STARTS WHAT. stage-a needs PREREG.md committed on main with a line
# `OWNER-YES-STAGE-A: <who, when, his words>`; it ends at gate A and holds no path to stage B. stage-b needs that, gate A's CONTINUE, and a
# go file whose first line is `OWNER-YES-STAGE-B: <who, when, his words>` and which has a line `gate_a_sha256: <sha256 of gate A's
# decision.json>`: it cannot be written before gate A is read.
# LEGS: a = a fresh student to 20M; a2 = its second 20M; b = the anchored fork to +10M; c = the second fork, from b's final, to +40M.
# A finished step leaves its record and is skipped, so the same command continues after a stop. HOLD = a line in $W/driver.status, exit 1,
# nothing further launches. Nothing is thinned or deleted. A run dir without an end record is never relaunched here: that is `resume`'s.
# Files: $W/driver.status, spend.tsv (stage, what, lineage, seconds), end_<leg>_s<n>.json, cross_<key>/decision.json (the ONLY place a
# number is written: the status line carries the class). $GROW1_* exist for the rehearsal; every launching command refuses when one is set.
set -u
MAIN=/home/goodlad/dev/gen3ai
PY=/home/goodlad/miniconda3/envs/gen3ai_torch28/bin/python3
REG=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
REL=designs/research_state/measurements/grow1_2026-12-24
MODELS=${GROW1_MODELS:-$MAIN/models}
W=${GROW1_W:-/home/goodlad/gen3ai_archive/grow1_2026-12-24/driver}
STUDENTS=${GROW1_STUDENTS:-/home/goodlad/gen3ai_archive/grow1_2026-12-24/students}
PIN=2120cd6722657a80a5afdacdd186afe8ab2fd37e
PIN_DIR=${GROW1_PIN_DIR:-/home/goodlad/dev/gen3ai-worktrees/grow1_pin}        # the guards resolve the argv there; made here if absent
READ_DIR=${GROW1_READ_DIR:-/home/goodlad/dev/gen3ai-worktrees/grow1_read}     # main's commit at stage A's start; the manifests are armed there
PLAY_DIR=/home/goodlad/dev/gen3ai-reads/x72_kakuna_15136b61                   # the crosses' play pin, COOL's
ARGVS=${GROW1_ARGV_DIR:-$REG}
CELL_S=6739                                # the memory cell's wall, 2026-12-28: inside the 80 h, before stage A's 26
CAP_A_S=93600; CAP_ALL_S=288000            # 26 and 80 GPU-h: launches and crosses
PRICE_A_S=12600; PRICE_BC_S=48600          # a launch starts only if its own price, or the longest of its leg so far, still fits
WALL_A_S=18000; WALL_BC_S=54000            # one launch: 5 h in stage A; b and c together 15 h
LIVE_S=${GROW1_LIVE_S:-300}; POLL_S=${GROW1_POLL_S:-5}; SETTLE_S=${GROW1_SETTLE_S:-30}
PLATEAU=(--window-steps 2000000 --min-gain 0.005 --cap-steps 20000000)
mkdir -p "$W"
say() { printf '%s GROW1W: %s\n' "$(date '+%F %T')" "$*" >> "$W/driver.status"; }
hold() { say "HOLD: $*"; exit 1; }
lane() { CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 PYTHONPATH="$MAIN/src" "$MAIN/scripts/ops/cpu_lane.sh" "$@"; }     # a guard never opens the card
guard() { ( cd "$MAIN" && lane "$PY" "$REG/grow1_guard.py" "$@" ); }
jget() { "$PY" -c 'import json,sys; print(json.load(open(sys.argv[1]))[sys.argv[2]])' "$1" "$2" 2>/dev/null; }
spent() { awk -F'\t' -v s="$1" '($1 == s || s == "all") {t += $4} END {print t + 0}' "$W/spend.tsv" 2>/dev/null || echo 0; }
spent_on() { awk -F'\t' -v n="$1" '$2 ~ /^launch/ && $3 == n {t += $4} END {print t + 0}' "$W/spend.tsv"; }
longest() { awk -F'\t' -v w="launch $1" '$2 == w && $4 > t {t = $4} END {print t + 0}' "$W/spend.tsv" 2>/dev/null || echo 0; }
stage_of() { case "$1" in a|a2) echo A;; *) echo B;; esac; }
run_of() { case "$1" in a|a2) echo "rb_grow1a_s550$2";; *) echo "rb_grow1$1_s550$2";; esac; }
step_of() { jget "$1/metadata.json" num_timesteps || echo 0; }
first_after() { ls "$1/checkpoints" 2>/dev/null | sed -n 's/^checkpoint_\([0-9]*\)_steps\.json$/\1/p' | sort -n | awk -v a="$2" '$1 > a {print; exit}'; }
newest() { ls "$1/checkpoints" 2>/dev/null | sed -n 's/^checkpoint_\([0-9]*\)_steps\.json$/\1/p' | sort -n | tail -1; }

preflight() {  # what every launching command needs; $TOKF and $OWNER set
  local f
  exec 9> "$W/driver.lock"; flock -n 9 || hold "another driver holds $W/driver.lock"
  [ -z "${GROW1_MODELS:-}${GROW1_W:-}${GROW1_STUDENTS:-}${GROW1_PIN_DIR:-}${GROW1_READ_DIR:-}${GROW1_ARGV_DIR:-}${GROW1_LIVE_S:-}${GROW1_POLL_S:-}${GROW1_SETTLE_S:-}${GROW1_DEVICE:-}${GROW1_B_STEPS:-}${GROW1_C_STEPS:-}" ] || hold "a rehearsal variable is set: this is never a rehearsal"
  [ "$(nice)" = 0 ] || hold "this driver runs at nice $(nice); a launch needs nice 0"
  [ -s "$TOKF" ] || hold "no lease token file at $TOKF"
  [ "$REG" = "$MAIN/$REL" ] || hold "this driver runs from $REG, not from main's committed registration"
  [ -z "$(git -C "$MAIN" status --porcelain -- "$REG" 2>/dev/null)" ] || hold "the registration directory differs from main's commit"
  registered "$REG/PREREG.md"
  [ ! -e "$HOME/.local/state/gen3ai/gpu_fault.json" ] || hold "the GPU-fault marker is present: this driver never clears it"
  [ "$(df -B1 --output=avail "$MODELS" | tail -1)" -gt 20000000000 ] || hold "under 20 GB of disk is free"
  TC=$(cd "$MAIN" && PYTHONPATH="$MAIN/src" "$PY" -m utils.core_split trainer-cpus) || hold "no trainer cores"
  [ -d "$PIN_DIR" ] || git -C "$MAIN" worktree add -q --detach "$PIN_DIR" "$PIN" 2>> "$W/worktree.log" || hold "no checkout of the pin at $PIN_DIR"
  [ "$(git -C "$PIN_DIR" rev-parse HEAD)" = "$PIN" ] || hold "$PIN_DIR is not at the pin"
  [ -d "$READ_DIR" ] || git -C "$MAIN" worktree add -q --detach "$READ_DIR" "$(git -C "$MAIN" rev-parse HEAD)" 2>> "$W/worktree.log" || hold "no read worktree at $READ_DIR"
  [ -f "$READ_DIR/$REL/PREREG.md" ] || hold "the read worktree $READ_DIR does not hold the registration"
  for f in "$REL/grow1_rule.py" "$REL/grow1_files.py" src/main/refcal/spec.py src/main/refcal/cross.py; do cmp -s "$MAIN/$f" "$READ_DIR/$f" || hold "the read worktree's $f is not main's (an amendment landed: the orchestrator says which rule holds)"; done
  ( cd "$READ_DIR/$REL" && PYTHONPATH="$READ_DIR/src" lane "$PY" grow1_rule.py selfcheck ) > "$W/selfcheck.log" 2>&1 || hold "the rule's selfcheck fails (see $W/selfcheck.log)"
  ( cd "$REG" && lane "$PY" make_argv.py --check && lane "$PY" archive_copies.py check ) > "$W/files_check.log" 2>&1 || hold "a banked file or an argv is not the registered one (see $W/files_check.log)"
}
registered() {  # <PREREG.md>
  [ -f "$1" ] || hold "no PREREG.md: GROW-1 is not registered"
  if grep -q 'REGISTERS NOTHING' "$1"; then hold "PREREG.md still says it registers nothing"; fi
  grep -qE '^OWNER-YES-STAGE-A: [^<@]{10,}' "$1" || hold "PREREG.md carries no 'OWNER-YES-STAGE-A:' line"
}
gate_a() { local k; for k in a2 a; do [ -f "$W/cross_$k/decision.json" ] && { echo "$W/cross_$k/decision.json"; return; }; done; }
go_b() {  # <go file>: stage B's own yes
  local f=${1:-} g; g=$(gate_a)
  [ -n "$f" ] && [ -f "$f" ] || hold "stage B needs its own go file"
  head -1 "$f" | grep -qE '^OWNER-YES-STAGE-B: [^<@]{10,}' || hold "$f does not begin with 'OWNER-YES-STAGE-B:'"
  [ -n "$g" ] && [ "$(jget "$g" class)" = CONTINUE ] || hold "stage B: gate A has not read CONTINUE"
  grep -qx "gate_a_sha256: $(sha256sum "$g" | cut -d' ' -f1)" "$f" || hold "$f does not name gate A's decision by its sha256"
  cp "$f" "$W/go_stage_b.txt"
}
leased() { case "$(cd "$MAIN" && scripts/ops/gpu_lease.sh status 2>&1 | head -1)" in "LEASED: lease owner '$OWNER',"*) return 0;; esac; return 1; }

argv_for() {  # <leg> <n>: the launch's filled argv, one file; sets AF (this launch's), RF (the argv that created the run), PARENT
  local L=$1 N=$2 e; AF="$W/argv_$1_s$2.txt"; RF="$AF"; PARENT=""
  case "$L" in
    a)  cp "$ARGVS/argv_stage_a_s550$N.txt" "$AF" ;;
    a2) RF="$W/argv_a_s$N.txt"; e="$W/end_a_s$N.json"
        printf -- '--restart-interval-hours 24 --pin-commit %s --model %s --max-lr 0.0006 --steps %s --device cuda --log-level periodic\n' "$PIN" "$(jget "$e" file)" "$(( $(jget "$e" step) + 20000000 ))" > "$AF" ;;
    b|c) e="$W/end_a2_s$N.json"; [ -f "$e" ] || e="$W/end_a_s$N.json"; [ -f "$e" ] || hold "s$N: stage A left no end record"
        sed -e "s|@END_A_FILE@|$(jget "$e" file)|" -e "s|@END_A_PLUS_10M@|$(( $(jget "$e" step) + ${GROW1_B_STEPS:-10000000} ))|" -e "s|@END_A_PLUS_40M@|$(( $(jget "$e" step) + ${GROW1_C_STEPS:-40000000} ))|" \
          "$ARGVS/argv_stage_${L}_s550$N.txt" > "$AF"
        [ "$L" = b ] || e="$W/end_b_s$N.json"; [ -f "$e" ] || hold "s$N: leg b left no end record"; PARENT=$(jget "$e" sha256) ;;
  esac
  if grep -q '@' <(tr ' ' '\n' < "$AF" | grep '^@'); then hold "s$N: a placeholder is left in $AF"; fi
}
target_of() { tr ' ' '\n' < "$1" | grep -A1 -x -- --steps | tail -1; }

want_of() {  # <leg> <n>: the lines the dry run must print
  printf '%s\n' "$PIN  (source: pin_commit)" "torch 2.8.0+cu126"
  case "$1" in
    a)  printf '%s\n' "role        : FRESH" "2 of 42 ARCH-surface key(s) differ from production" "5 of 33 RECIPE knob(s) differ from recipe.fresh" "every differing knob was TYPED" ;;
    a2) printf '%s\n' "role        : RESTART of $MODELS/rb_grow1a_s550$2" ;;
    b)  printf '%s\n' "role        : FORK of $MODELS/rb_grow1a_s550$2" "fork_lr                  6.977041180841337e-05 (TYPED)" "magnet_kl_coef           1.0        (TYPED)" ;;
    c)  printf '%s\n' "role        : FORK of $MODELS/rb_grow1b_s550$2" "magnet_kl_coef           0.05       (TYPED)" "ent_coef                 0.0        (TYPED)" ;;
  esac
}
dry() {  # <leg> <n>: the actual launch, creating nothing
  local D="$W/$1_s$2.dryrun.txt" rc want
  ( cd "$MAIN" && env -u CUDA_VISIBLE_DEVICES -u GEN3AI_MODELS_DIR GEN3AI_GPU_LEASE_TOKEN_FILE="$TOKF" PYTHONPATH="$MAIN/src" "$PY" -m main.launcher --dry-run $(cat "$AF") ) > "$D" 2>&1
  rc=$?; [ "$rc" = 0 ] || hold "$1 s$2: the dry run exited $rc (see $D)"
  while IFS= read -r want; do grep -qF -- "$want" "$D" || hold "$1 s$2: the dry run does not print '$want' (see $D)"; done < <(want_of "$1" "$2")
}

stop() { date '+%F %T' > "$1"; kill -TERM -- "-$2" 2>/dev/null; }

# the watcher of one launch. Every child start is checked from the kernel's copy of its argv; what each start printed, once T2 is up; the
# record at the first checkpoint; the logged rows every LIVE_S; the wall; in leg a the stop measure at every checkpoint. A FAIL stops the
# launcher's process group and leaves a .void marker: the driver HOLDs
watch() {  # <leg> <n> <launcher log> <launcher pid> <start step>
  local L=$1 N=$2 log=$3 lp=$4 S0=$5 RUN seen=" " pid argv up=0 saved=0 paced=0 z last=0 t0 tl=0 G="$W/$1_s$2" starts=0 rc prev
  RUN="$MODELS/$(run_of "$L" "$N")"; t0=$SECONDS
  bad() { say "VOID $L s$N: $*; stopping the launcher's process group $lp"; stop "$G.void" "$lp"; }
  while [ -d "/proc/$lp" ]; do
    for pid in $(sed -n 's/.*Child PID \([0-9][0-9]*\) started.*/\1/p' "$log" 2>/dev/null); do
      case "$seen" in *" $pid "*) continue;; esac
      seen="$seen$pid "
      argv=$(tr '\0' ' ' < "/proc/$pid/cmdline" 2>/dev/null); [ -n "$argv" ] || argv="UNCAPTURED the child was gone before its argv was read"
      printf '%s child %s: %s\n' "$(date '+%F %T')" "$pid" "$argv" >> "$G.childargv.txt"; starts=$((starts + 1))
      if guard starts "$G.expected_child.json" "$G.childargv.txt" "$RUN" > "$G.starts.log" 2>&1; then say "START-CHECK $L s$N: child $pid is a sound start"
      else bad "START: $(grep -m1 PROBLEM "$G.starts.log" | cut -c1-260)"; return 0; fi
    done
    if [ "$starts" -gt "$up" ] && [ "$(grep -ac 'T2 up in ' "$log")" -ge "$starts" ]; then
      up=$starts
      if guard lines "$L" "$RF" "$log" "$starts" > "$G.lines.log" 2>&1; then say "LINE-CHECK $L s$N: OK at start $starts"
      else bad "LINES: $(grep -m1 PROBLEM "$G.lines.log" | cut -c1-260)"; return 0; fi
    fi
    if [ "$saved" = 0 ] && z=$(first_after "$RUN" "$S0") && [ -n "$z" ]; then
      saved=1; sleep "$SETTLE_S"
      guard record "$L" "$AF" "$RUN" --registered "$RF" --pin-tree "$PIN_DIR" --step "$z" --parent-sha256 "$PARENT" > "$G.first_save.log" 2>&1; rc=$?
      if [ "$rc" = 0 ]; then say "FIRST-SAVE $L s$N: the record is the registered launch at step $z"
      else bad "FIRST-SAVE (exit $rc): $(grep -m1 PROBLEM "$G.first_save.log" | cut -c1-260)"; return 0; fi
    fi
    if [ $((SECONDS - tl)) -ge "$LIVE_S" ] && ls "$RUN"/tb > /dev/null 2>&1; then
      tl=$SECONDS; guard live "$L" "$AF" "$RUN" > "$G.live.log" 2>&1; rc=$?
      if [ "$rc" != 0 ]; then bad "LIVE (exit $rc): $(grep -m1 PROBLEM "$G.live.log" | cut -c1-260)"; return 0; fi
    fi
    [ $((SECONDS - t0)) -le "$WALL" ] || { bad "past its wall of $WALL s"; return 0; }
    z=$(newest "$RUN"); z=${z:-0}
    if [ "$z" -gt "$last" ]; then
      prev=$last; last=$z
      if [ "$paced" = 0 ] && [ "$z" -ge $((S0 + 4000000)) ]; then paced=1; say "PACE $L s$N: $(guard pace "$RUN" 2>&1 | grep PACE | tr '\n' ' ')"; fi
      if [ "$L" = a ] && [ "$z" -ge 4000000 ] && [ "$z" -lt 19900000 ]; then
        ( cd "$MAIN" && lane "$PY" -m main.online_teacher status "$RUN" "${PLATEAU[@]}" ) > "$G.status.log" 2>&1; rc=$?
        case $rc in
          10) ;;
          0) if grep -q 'STOP: plateau' "$G.status.log"; then echo "$z" > "$G.plateau"; say "PLATEAU a s$N: agreement gained under 0.005 over the last 2M steps; the student is its checkpoint at $z"; kill -TERM "$lp"; fi; [ -e "$G.plateau" ] && return 0 ;;
          *) bad "the stop measure exited $rc (see $G.status.log)"; return 0 ;;
        esac
      fi
    fi
    sleep "$POLL_S"
  done
}

launch() {  # <leg> <n> <start step> <launcher command...>: its own process group, watched to its end; sets RC
  local L=$1 N=$2 S0=$3 G="$W/$1_s$2" LP f; shift 3
  for f in "$G.launcher.log" "$G.childargv.txt"; do [ ! -e "$f" ] || mv "$f" "$f.before_$(date +%s%N)"; done
  rm -f "$G.void"
  ( exec 9>&-; exec setsid "$@" ) >> "$G.launcher.log" 2>&1 < /dev/null &
  LP=$!
  watch "$L" "$N" "$G.launcher.log" "$LP" "$S0" &
  wait "$LP"; RC=$?
  wait
}
start_launcher() {  # <leg> <n> <start step>: the launch itself (the rehearsal replaces it)
  ( cd "$MAIN" || exit 1; export PYTHONPATH="$MAIN/src" GEN3AI_GPU_LEASE_TOKEN_FILE="$TOKF"; unset CUDA_VISIBLE_DEVICES GEN3AI_MODELS_DIR
    launch "$1" "$2" "$3" taskset -c "$TC" "$PY" -m main.launcher $(cat "$AF"); exit "$RC" )
}

fits() {  # <leg> <n>: this launch's own length against its stage's cap, the whole's, and its wall
  local L=$1 N=$2 need long s; s=$(stage_of "$L"); long=$(longest "$L"); need=$PRICE_A_S
  case "$L" in a|a2) WALL=$WALL_A_S ;; b) need=$((PRICE_BC_S / 4)); WALL=$WALL_BC_S ;; c) need=$((PRICE_BC_S * 3 / 4)); WALL=$((WALL_BC_S - $(awk -F'\t' -v n="$N" '$2 == "launch b" && $3 == n {t += $4} END {print t + 0}' "$W/spend.tsv"))) ;; esac
  [ "$long" -le "$need" ] || need=$long
  [ "$s" = B ] || [ $(( $(spent A) + need )) -le "$CAP_A_S" ] || hold "$L s$N: stage A has spent $(spent A) s and a launch takes $need s: past its $CAP_A_S s"
  [ $(( CELL_S + $(spent all) + need )) -le "$CAP_ALL_S" ] || hold "$L s$N: $((CELL_S + $(spent all))) s are spent and a launch takes $need s: past the experiment's $CAP_ALL_S s"
}

leg() {  # <leg> <n>: one launch, from its argv to its end record; a leg with an end record is skipped
  local L=$1 N=$2 RUN S0=0; RUN="$MODELS/$(run_of "$L" "$N")"
  if [ -f "$W/end_$1_s$2.json" ]; then say "SKIP $L s$N: it ended at step $(jget "$W/end_$1_s$2.json" step)"; return; fi
  argv_for "$L" "$N"
  if [ "$L" = a2 ]; then S0=$(jget "$W/end_a_s$N.json" step)
    [ "$(step_of "$RUN")" -le "$S0" ] || [ -f "$W/a_s$N.plateau" ] && [ ! -e "$W/a2_s$N.begun" ] || hold "a2 s$N: a second 20M began and did not finish (\`resume\`, on the orchestrator's ruling)"
  else
    [ ! -e "$RUN" ] || hold "$L s$N: $RUN exists without an end record (\`resume\`, on the orchestrator's ruling)"
    [ -z "$PARENT" ] || S0=$(jget "$W/end_$([ "$L" = c ] && echo b || { [ -f "$W/end_a2_s$N.json" ] && echo a2 || echo a; })_s$N.json" step)
  fi
  fly "$L" "$N" "$S0"
}
fly() {  # <leg> <n> <start step>: $AF, $RF and $PARENT are set
  local L=$1 N=$2 S0=$3 G="$W/$1_s$2" t0 rc pid
  leased || hold "$L s$N: the GPU lease is not $OWNER's"
  fits "$L" "$N"; dry "$L" "$N"
  guard expect "$AF" "$MODELS/$(run_of "$L" "$N")" "$G.expected_child.json" > "$G.expect.log" 2>&1 || hold "$L s$N: the first child's argv cannot be derived (see $G.expect.log)"
  t0=$(date +%s); date '+%F %T' > "$G.begun"; say "START $L s$N: python -m main.launcher $(cut -c1-120 "$AF") ... to $(target_of "$AF")"
  start_launcher "$L" "$N" "$S0"; rc=$?
  t0=$(( $(date +%s) - t0 )); printf '%s\tlaunch %s\t%s\t%s\n' "$(stage_of "$L")" "$L" "$N" "$t0" >> "$W/spend.tsv"
  for pid in $(sed -n 's/^\S* \S* child \([0-9]*\):.*/\1/p' "$G.childargv.txt" 2>/dev/null); do
    timeout 200 bash -c "while [ -d /proc/$pid ]; do sleep 1; done" || hold "$L s$N: the launcher is gone and its trainer $pid still runs"
  done
  say "END $L s$N: launcher exit $rc after $t0 s (stage $(stage_of "$L") $(spent "$(stage_of "$L")") s); recorded step $(step_of "$MODELS/$(run_of "$L" "$N")")"
  [ ! -e "$G.void" ] || hold "$L s$N: a guard stopped the launch (the VOID line above)"
  finish "$L" "$N" "$rc"
}
finish() {  # <leg> <n> <launcher exit>: the end guards, the archive copy, the end record
  local L=$1 N=$2 rc=$3 RUN G="$W/$1_s$2" z f why=target step tag; RUN="$MODELS/$(run_of "$L" "$N")"
  local opt=()
  if [ -s "$G.plateau" ]; then z=$(cat "$G.plateau"); f="$RUN/checkpoints/checkpoint_${z}_steps.zip"; opt=(--step "$z"); why=plateau
  else
    [ "$rc" = 0 ] || hold "$L s$N: the launcher exited $rc (§7 says which case; \`resume\` is the orchestrator's ruling)"
    f="$RUN/final_model.zip"
  fi
  [ -f "$f" ] || hold "$L s$N: no $f"
  guard record "$L" "$AF" "$RUN" --registered "$RF" --pin-tree "$PIN_DIR" --parent-sha256 "$PARENT" "${opt[@]}" > "$G.end_record.log" 2>&1 || hold "$L s$N: the end record guard: $(grep -m1 PROBLEM "$G.end_record.log" | cut -c1-260)"
  guard lines "$L" "$RF" "$G.launcher.log" "$(wc -l < "$G.childargv.txt")" > "$G.lines.log" 2>&1 || hold "$L s$N: the start lines: $(grep -m1 PROBLEM "$G.lines.log" | cut -c1-260)"
  guard live "$L" "$AF" "$RUN" > "$G.live.log" 2>&1 || hold "$L s$N: the logged rows: $(grep -m1 PROBLEM "$G.live.log" | cut -c1-260)"
  case "$L" in a) tag=a20M;; a2) tag=a40M;; b) tag=b10M;; c) tag=b40M;; esac
  [ -d "$STUDENTS/$(run_of "$L" "$N")_$tag" ] || ( cd "$REG" && GROW1_STUDENTS="$STUDENTS" lane "$PY" grow1_files.py bank "$RUN" "$tag" --file "$f" ) > "$G.bank.log" 2>&1 || hold "$L s$N: the archive copy failed (see $G.bank.log)"
  "$PY" - "$STUDENTS/$(run_of "$L" "$N")_$tag/finals.json" "$f" "$why" "$W/end_${L}_s$N.json" <<'PYEOF' || hold "$L s$N: no end record"
import json, sys
r = json.load(open(sys.argv[1]))
json.dump({"file": sys.argv[2], "step": r["step"], "sha256": r["files"]["final_model.zip"]["sha256"], "why": sys.argv[3]}, open(sys.argv[4], "w"))
PYEOF
  say "GUARDS $L s$N: OK at step $(jget "$W/end_${L}_s$N.json" step) ($why); $(grep -m1 '^live:' "$G.live.log" | cut -c7-)"
}

cross() {  # <a1|a|a2|b1|b> [<control hours>]: arm, play the three legs, decide ONCE; sets OUTCOME
  local K=$1 H=${2:-} D="$W/cross_$1" leg t0 rc n ho=() s; s=$(case "$K" in a*) echo A;; *) echo B;; esac)
  if [ ! -f "$D/decision.json" ]; then
    leased || hold "cross $K: the GPU lease is not $OWNER's"
    mkdir -p "$D"
    if [ "$K" = a ] || [ "$K" = a2 ]; then
      for n in 1 2 3; do
        ( cd "$MAIN" && lane "$PY" -m main.online_teacher handover "$MODELS/rb_grow1a_s550$n" --window-steps 2000000 --max-excess 0.005 ) > "$D/handover_s$n.log" 2>&1; rc=$?
        case $rc in 0|11) ho+=("$n=$rc");; *) hold "cross $K: the hand-over check of s$n exited $rc (see $D/handover_s$n.log)";; esac
      done
    fi
    ( cd "$READ_DIR/$REL" && PYTHONPATH="$READ_DIR/src" lane "$PY" grow1_files.py arm "$K" "$STUDENTS" ${H:+--hours "$H"} ) > "$D/arm.log" 2>&1 || hold "cross $K: the manifest was not armed (see $D/arm.log)"
    t0=$(date +%s)
    for leg in forum72 heldout72_hpfix p72; do
      [ -f "$D/$leg/report.json" ] || play "$K" "$leg" "$D" > "$D/$leg.out" 2>&1 || { printf '%s\tcross %s\t-\t%s\n' "$s" "$K" "$(( $(date +%s) - t0 ))" >> "$W/spend.tsv"; hold "cross $K: leg $leg did not finish (see $D/$leg.out: it can print scores; the same command resumes it)"; }
    done
    printf '%s\tcross %s\t-\t%s\n' "$s" "$K" "$(( $(date +%s) - t0 ))" >> "$W/spend.tsv"
    ( cd "$READ_DIR/$REL" && PYTHONPATH="$READ_DIR/src" lane "$PY" grow1_rule.py decide --cross "$K" --legs "$D"/{forum72,heldout72_hpfix,p72}/report.json --handover "${ho[@]}" --out "$D/decision.json" ) > "$D/decide.log" 2>&1
    cp "$READ_DIR/$REL/files_$K.json" "$D/files_$K.json"
    [ -f "$D/decision.json" ] || hold "cross $K: not decided (see $D/decide.log)"
  fi
  OUTCOME=$(jget "$D/decision.json" class)
  say "CROSS $K: $OUTCOME"                                  # the class alone: §5.3 quotes no number of a look
}
play() {  # <cross> <leg> <dir>: one leg on the card, from the read worktree (the rehearsal replaces it)
  ( cd "$READ_DIR" && env -u CUDA_VISIBLE_DEVICES -u GEN3AI_MODELS_DIR GEN3AI_GPU_LEASE_TOKEN_FILE="$TOKF" PYTHONPATH="$READ_DIR/src" "$PY" -m main.refcal.cross drive \
      --registration "grow1_$1" --leg "$2" --pin-dir "$PLAY_DIR" --work-dir "$3/$2" --ledger-root "$W/_ledger" --device cuda ) < /dev/null
}

stage_a() {
  local n
  [ ! -f "$W/STAGE_A_ENDED" ] || { say "STAGE A HAS ENDED: $(cat "$W/STAGE_A_ENDED")"; return; }
  leg a 1; cross a1
  case "$OUTCOME" in GO-ON) ;; STOP) echo STOP-ROUTE > "$W/STAGE_A_ENDED"; say "STAGE A ENDS at lineage 1's look: STOP-ROUTE"; return ;; *) hold "cross a1: $OUTCOME: the orchestrator's" ;; esac
  leg a 2; leg a 3; cross a
  if [ "$OUTCOME" = SECOND-20M ]; then for n in 1 2 3; do leg a2 "$n"; done; cross a2; fi
  case "$OUTCOME" in CONTINUE|STOP-ROUTE) ;; *) hold "gate A: $OUTCOME: the orchestrator's" ;; esac
  echo "$OUTCOME" > "$W/STAGE_A_ENDED"
  say "STAGE A ENDS: $OUTCOME, $(spent A) s. Stage B is a separate yes: nothing further starts"
}
hours() { awk -v s="$1" -v n="$2" 'BEGIN {printf "%.4f", s / n / 3600}'; }
stage_b() {
  local n t=0
  [ ! -f "$W/STAGE_B_ENDED" ] || { say "STAGE B HAS ENDED: $(cat "$W/STAGE_B_ENDED")"; return; }
  leg b 1; leg c 1; cross b1 "$(hours "$(spent_on 1)" 1)"
  case "$OUTCOME" in GO-ON) ;; STOP) echo "STOP at lineage 1's look" > "$W/STAGE_B_ENDED"; say "STAGE B ENDS at lineage 1's look: STOP"; return ;; *) hold "cross b1: $OUTCOME: the orchestrator's" ;; esac
  for n in 2 3; do leg b "$n"; leg c "$n"; done
  for n in 1 2 3; do t=$((t + $(spent_on "$n"))); done
  cross b "$(hours "$t" 3)"
  case "$OUTCOME" in AHEAD|NOT-AHEAD) ;; *) hold "gate B: $OUTCOME: the orchestrator's" ;; esac
  echo "$OUTCOME" > "$W/STAGE_B_ENDED"; say "GROW-1 COMPLETE: $OUTCOME, $((CELL_S + $(spent all))) s with the memory cell"
}
resume() {  # <leg> <n> <checkpoint step>
  local L=$1 N=$2 Z=$3 RUN f; RUN="$MODELS/$(run_of "$L" "$N")"; f="$RUN/checkpoints/checkpoint_${Z}_steps.zip"
  case "$L$N" in a[123]|a2[123]|b[123]|c[123]) ;; *) hold "resume: no leg $L of student $N";; esac
  [ ! -f "$W/end_${L}_s$N.json" ] || hold "resume $L s$N: it has ended"
  [ -f "$f" ] && [ -f "${f%.zip}.json" ] || hold "resume $L s$N: no committed checkpoint $f"
  argv_for "$L" "$N"; local T; T=$(target_of "$AF")
  [ "$Z" -lt "$T" ] || hold "resume $L s$N: the checkpoint is past the target $T"
  AF="$W/argv_resume_${L}_s$N.txt"
  printf -- '--restart-interval-hours 24 --pin-commit %s --model %s --max-lr 0.0006 --steps %s --device %s --log-level periodic\n' "$PIN" "$f" "$T" "${GROW1_DEVICE:-cuda}" > "$AF"
  sha256sum "$f" >> "$W/resumes.sha256"; rm -f "$W/${L}_s$N.plateau"
  say "RESUME $L s$N from its own checkpoint $Z to $T"
  want_of() { printf '%s\n' "$PIN  (source: pin_commit)" "torch 2.8.0+cu126" "role        : RESTART of $MODELS/$(run_of "$1" "$2")"; }
  fly "$L" "$N" "$Z"
  say "RESUME $L s$N COMPLETE: the stage's own command continues"
}
usage() { sed -n '4,11p' "${BASH_SOURCE[0]}" >&2; exit 2; }
main() {
  local c=${1:-} n; [ $# -gt 0 ] && shift
  case "$c" in
    ready|stage-a|stage-b) [ $# -ge 2 ] || usage; TOKF=$1; OWNER=$2; preflight ;;
    resume) [ $# -ge 5 ] || usage; TOKF=$4; OWNER=$5; preflight ;;
    check) [ $# = 2 ] || usage; argv_for "$1" "$2"; n="$MODELS/$(run_of "$1" "$2")"; guard live "$1" "$AF" "$n"; guard record "$1" "$AF" "$n" --registered "$RF" --pin-tree "$PIN_DIR" --parent-sha256 "$PARENT" --step "$(newest "$n")"; exit $? ;;
    *) usage ;;
  esac
  case "$c" in
    ready) leased || hold "ready: the GPU lease is not $OWNER's"
      for n in 1 2 3; do argv_for a "$n"; [ ! -e "$MODELS/rb_grow1a_s550$n" ] || hold "ready: rb_grow1a_s550$n exists"; dry a "$n"; done
      say "READY: preflight and the three stage-A dry runs hold (exit 0); nothing was launched"; echo READY; exit 0 ;;
    stage-a) say "ARMED stage A: pin ${PIN:0:8}, trainer cores $TC, lease owner $OWNER, $(spent A) s already spent"; stage_a ;;
    stage-b) go_b "${3:-}"; say "ARMED stage B: $(head -1 "$W/go_stage_b.txt" | cut -c1-160)"; stage_b ;;
    resume) case "$1" in b|c) go_b "${6:-}";; esac; resume "$1" "$2" "$3" ;;
  esac
}
[ "${BASH_SOURCE[0]}" = "$0" ] && { main "$@"; exit $?; }
true
