#!/usr/bin/env bash
#
# ladder_drift_regular.sh — the REGULAR check that the live battle reader still reads the public Showdown server, and
# that nothing a gen 3 battle runs or prints changed upstream (designs/ops/ladder_drift_regular.md).
#
# USAGE
#   scripts/ops/ladder_drift_regular.sh run [scan args...]   run it now (about a minute of one core, low priority)
#   scripts/ops/ladder_drift_regular.sh print                print the command `run` executes, and exit
#   scripts/ops/ladder_drift_regular.sh timer-print          print the two systemd user units of the daily timer
#   scripts/ops/ladder_drift_regular.sh timer-install        write them, and enable the timer (daily, 06:20)
#   scripts/ops/ladder_drift_regular.sh timer-remove         disable the timer and delete the two units
#
# `run` is `src/main/ladder_drift_scan.py --regular`: 60 of the newest public gen3ou replays through the reader from
# both seats, the source checks on a fresh sparse clone of Showdown master (effect lines, the source census against
# the reviewed baseline, the format spec), and 200 games on master's own simulator with the reading compared to the
# simulator's truth. It reads the public replay archive and the public GitHub repository only, with a generic
# client name; it never logs in, opens a battle or connects a websocket.
#
# It runs at nice 19 on the agent cores, with no GPU, under mem_cap.sh's short lane (4 GB, at most 10 minutes: an
# overrun is killed, exit 88). It does NOT queue behind other heavy jobs for hours: it asks for a heavy slot once a
# minute for 20 minutes, then gives up, writes a report that says so, and exits 87. The report is
# ~/.local/state/gen3ai/ladder_drift_regular.json and the same text as .txt beside it (--report FILE moves it); the
# downloads live in $GEN3AI_DRIFT_CACHE (default ~/.cache/gen3ai/ladder_drift). EXIT: 0 clean, 1 drift (the report
# names it), 2 no replays or a bad invocation, 87 gave up waiting for a slot, 88 overrun. A drift REVOKES the ladder's
# green (main.ladder_guard); a clean run never grants one.
#
# TURN THE TIMER OFF: `scripts/ops/ladder_drift_regular.sh timer-remove` (or `systemctl --user disable --now
# gen3ai-ladder-drift.timer`).
set -u
# shellcheck source=_common.sh
source "$(dirname "${BASH_SOURCE[0]}")/_common.sh"

usage() { sed -n '3,29s/^# \{0,1\}//p' "${BASH_SOURCE[0]}"; }
case "${1:-}" in
    -h|--help) usage; exit 0 ;;
    run|print|timer-print|timer-install|timer-remove) mode="$1"; shift ;;
    *) usage >&2; exit 2 ;;
esac

UNIT=gen3ai-ladder-drift
root="$(ops_repo_root)"

# ---- the daily timer -------------------------------------------------------------------------------------------------
unit_dir="${XDG_CONFIG_HOME:-$HOME/.config}/systemd/user"
service_text() {
    # the MAIN checkout's script: a worktree may be removed, main is where landed code lives
    cat <<EOF
[Unit]
Description=gen3ai: the regular drift check of the live reader against the public Showdown server

[Service]
Type=oneshot
ExecStart=$(ops_main_checkout)/scripts/ops/ladder_drift_regular.sh run
Nice=19
IOSchedulingClass=idle
# it reports to its file only (the script's header names it)
StandardOutput=null
StandardError=null
EOF
}
timer_text() {
    cat <<EOF
[Unit]
Description=gen3ai: the regular drift check, daily

[Timer]
OnCalendar=*-*-* 06:20
RandomizedDelaySec=10min
Persistent=true

[Install]
WantedBy=timers.target
EOF
}
case "$mode" in
    timer-print)
        printf '# %s/%s.service\n' "$unit_dir" "$UNIT"; service_text
        printf '\n# %s/%s.timer\n' "$unit_dir" "$UNIT"; timer_text
        exit 0 ;;
    timer-install)
        mkdir -p "$unit_dir"
        service_text > "$unit_dir/$UNIT.service"
        timer_text > "$unit_dir/$UNIT.timer"
        systemctl --user daemon-reload && systemctl --user enable --now "$UNIT.timer" || exit 1
        systemctl --user list-timers "$UNIT.timer" --no-pager
        exit 0 ;;
    timer-remove)
        systemctl --user disable --now "$UNIT.timer" 2>/dev/null
        rm -f "$unit_dir/$UNIT.service" "$unit_dir/$UNIT.timer"
        systemctl --user daemon-reload
        echo "ladder_drift_regular: the timer is off and its units are deleted"
        exit 0 ;;
esac

# ---- run / print -----------------------------------------------------------------------------------------------------
py="$(ops_python)"
export PYTHONPATH="$root/src" CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1
cpus="$("$py" -m utils.core_split agent-cpus)" || { echo "ladder_drift_regular: cannot read the agent cores" >&2; exit 2; }
cache="${GEN3AI_DRIFT_CACHE:-${XDG_CACHE_HOME:-$HOME/.cache}/gen3ai/ladder_drift}"
mem_cap="${GEN3AI_DRIFT_MEM_CAP:-$root/scripts/ops/mem_cap.sh}"      # a test names a stand-in
tries="${GEN3AI_DRIFT_SLOT_TRIES:-20}"                                # one a minute: 20 minutes
pause="${GEN3AI_DRIFT_SLOT_PAUSE_S:-60}"
scan=("$py" "$root/src/main/ladder_drift_scan.py" --regular --cache "$cache" "$@")
# --no-wait: a busy box answers at once (exit 87) instead of queueing this check behind 45-minute chunks
cmd=("$mem_cap" --name ladder-drift --no-wait --max-s 600 4 nice -n 19 taskset -c "$cpus" "${scan[@]}")
if [ "$mode" = print ]; then
    printf '%q ' "${cmd[@]}"; printf '\n'
    exit 0
fi
mkdir -p "$cache"
n=0
while [ "$n" -lt "$tries" ]; do
    n=$((n + 1))
    "${cmd[@]}"
    rc=$?
    [ "$rc" -ne 87 ] && exit "$rc"
    [ "$n" -lt "$tries" ] && sleep "$pause"
done
"${scan[@]}" --gave-up "no heavy slot came free in $tries tries, ${pause} s apart (the box was busy with other capped jobs); nothing was checked"
exit 87
