#!/bin/bash
# H2 XCAL, ENGINE 2 ON forum72 (PREREG Amendment 3): the far end of the pass engine 1 is playing, on the TRAINER cores, only
# while nothing trains and no GPU lease is held.  setsid /home/goodlad/gen3ai_archive/h2_xcal/forum_engine2.sh </dev/null >/dev/null 2>&1 &
# Engine 1 (run_legs.sh forum72) plays each pass from its first cell and owns the leg's ONE read. This engine plays the LAST n
# cells of pass 1 (play_tail.py --part pass1), waits for engine 1's drive to start (pass 1 whole), then the LAST n cells of
# pass 2. n is sized from the recorded-cell COUNTS so that it ends before engine 1 arrives (48 % of what is left, less a margin).
# Same guards and stop rules as engine2.sh: refuses under a lease or a live run; ends at a cell boundary when moved off the
# trainer cores, when a run goes live, when a lease is taken, or on $OUT/engine2.stop. NEVER start it after a reboot.
# E2_OUT / E2_ROOT / E2_REH / E2_N1 / E2_N2: a rehearsal alone; a counted start sets none of them.
set -u
A=/home/goodlad/gen3ai_archive/h2_xcal; OUT=${E2_OUT:-$A}; ROOT=${E2_ROOT:-$A/_ledger}; REH=${E2_REH:-}
CODE=/home/goodlad/dev/gen3ai-worktrees/h2-cpu-ship; REG=$CODE/designs/research_state/measurements/h2_xcal_2026-12-21
LEG=forum72; PIN=/home/goodlad/dev/gen3ai-reads/x72_kakuna_15136b61; P1=63; P2=280; [ -n "$REH" ] && { P1=7; P2=14; }
export CUDA_VISIBLE_DEVICES="" PYTHONPATH=$CODE/src GEN3AI_PYTHON=/home/goodlad/miniconda3/envs/gen3ai_torch28/bin/python3
unset GEN3AI_TEST_ALLOW_GPU GEN3AI_GPU_LEASE_TOKEN
say() { echo "$(date '+%F %T') engine2 $*" >> "$OUT/status"; }
cd $CODE || exit 2; [ -f "$REG/play_tail.py" ] || exit 2
exec 8>"$OUT/lock2"; flock -n 8 || { say "REFUSED: a second engine holds the lock"; exit 3; }
[ -f "$OUT/leg_$LEG/read.json" ] && { say "$LEG already counted"; exit 0; }
TC=$($GEN3AI_PYTHON -m utils.core_split trainer-cpus) || exit 2
live() { $GEN3AI_PYTHON -m utils.core_split show | grep -q 'no training launcher or trainer is live'; }
leased() { scripts/ops/gpu_lease.sh status 2>&1 | grep -q '^LEASED'; }
live || { say "REFUSED: a training run is live"; exit 3; }
leased && { say "REFUSED: a GPU lease is held"; exit 3; }
[ "$(git -C $PIN rev-parse HEAD)" = 15136b61634b667bb9da5ccc6647ff9265238829 ] && [ -z "$(git -C $PIN status --porcelain)" ] \
    || { say "REFUSED: the pin checkout is not clean at 15136b61"; exit 3; }
rm -f "$OUT/engine2.stop"
say "START $LEG tail pid $$ on $TC code $(git rev-parse --short HEAD)"
n_of() { local n; n=$(cat "$@" 2>/dev/null | grep '^\[h2h\] batch ' | grep -vc 'skipped$'); echo "${n:-0}"; }   # recorded, not skipped
kids() { ps -o pid= --ppid "$1" 2>/dev/null | tr -d ' '; }
stop_why() {   # prints why this engine must stop, or nothing; $1 = a pid whose affinity to check (may be empty)
    local now=""; [ -n "${1:-}" ] && now=$(taskset -cp "$1" 2>/dev/null | sed 's/.*: //')
    if [ -n "$now" ] && [ "$now" != "$TC" ]; then echo "moved to $now"
    elif [ -e "$OUT/engine2.stop" ]; then echo "stop file"
    elif ! live; then echo "a training run is live"
    elif leased; then echo "a GPU lease is held"; fi; }
tail_play() {   # $1 = pass1|pass2, $2 = n; returns the player's exit code, or 4 after a stop
    local part=$1 n=$2 work="$OUT/tail_${1}_$LEG" why="" at=0 D c p e
    say "$LEG tail of $part starts: the last $n cells"
    nice -n 19 taskset -c "$TC" "$GEN3AI_PYTHON" "$REG/play_tail.py" --leg $LEG --part $part --cells $n --work-dir "$work" \
        --ledger-root "$ROOT" --cpus "$TC" ${REH:+--rehearsal-pairs $REH} >> "$work.out" 2>&1 8>&- &
    D=$!
    while [ -d /proc/$D ] && [ "$(awk '{print $3}' /proc/$D/stat 2>/dev/null)" != Z ]; do
        sleep 10
        if [ -z "$why" ]; then
            why=$(stop_why $D); [ -n "$why" ] && { at=$(n_of "$work/run.log"); say "will stop at the next cell boundary: $why"; }
        elif [ "$(n_of "$work/run.log")" != "$at" ]; then
            c=""; for p in $(kids $D); do grep -qa 'play-many' /proc/$p/cmdline 2>/dev/null && { c=$p; break; }; done
            say "cell boundary: SIGTERM to its play ${c:-none}"; [ -n "$c" ] && kill -TERM "$c"; break
        fi
    done
    wait $D; e=$?; say "$LEG tail of $part exit $e"
    [ -n "$why" ] && return 4; return $e; }
wait_for() {   # wait (at most 30 h) for a status line of engine 1; stops on a stop rule or when engine 1's lock is free
    local i why
    for i in $(seq 10800); do
        grep -q "engine1 $1" "$OUT/status" && return 0
        why=$(stop_why ""); [ -n "$why" ] && { say "stopped while waiting: $why"; return 4; }
        ( exec 6>>"$OUT/lock1"; flock -n 6 ) && { grep -q "engine1 $1" "$OUT/status" && return 0; say "engine 1 is not running and never logged '$1'"; return 5; }
        sleep 10
    done; return 5; }
wait_for "$LEG pass 1 starts" || exit $?
if ! grep -q "engine1 $LEG pass 1 exit 0" "$OUT/status"; then
    d=$(n_of "$OUT/pass1_$LEG/run.log" "$OUT/tail_pass1_$LEG/run.log"); n=${E2_N1:-$(( (P1 - d) * 48 / 100 - 2 ))}
    if [ "$n" -ge 2 ]; then tail_play pass1 "$n" || exit $?; else say "pass 1: nothing worth taking ($d of $P1 recorded)"; fi
fi
wait_for "$LEG drive starts" || exit $?
d=$(n_of "$OUT/leg_$LEG/run.log" "$OUT/tail_pass2_$LEG/run.log"); n=${E2_N2:-$(( (P2 - d) * 48 / 100 - 3 ))}
if [ "$n" -ge 2 ]; then tail_play pass2 "$n" || exit $?; else say "pass 2: nothing worth taking ($d of $P2 recorded)"; fi
say "$LEG tail engine done"
