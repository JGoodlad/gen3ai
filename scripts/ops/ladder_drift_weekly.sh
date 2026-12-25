#!/usr/bin/env bash
#
# ladder_drift_weekly.sh — the REGULAR check that the live battle reader still reads the public Showdown server, and
# that nothing a gen 3 battle runs or prints changed upstream (designs/ops/ladder_drift_weekly.md).
#
# USAGE
#   scripts/ops/ladder_drift_weekly.sh run [scan args...]     run it now (about 3 minutes, one core, low priority)
#   scripts/ops/ladder_drift_weekly.sh print                  print the command `run` would execute, and exit
#
# `run` is `src/main/ladder_drift_scan.py --weekly`: 60 of the newest public gen3ou replays through the reader from
# both seats, the source checks on a fresh sparse clone of Showdown master (effect lines, the source census against
# the reviewed baseline, the format spec), and 200 games on master's own simulator with the reading compared to the
# simulator's truth. It reads the public replay archive and the public GitHub repository only, with a generic
# client name; it never logs in, opens a battle or connects a websocket.
#
# It runs at nice 19 on the agent cores, with no GPU, under mem_cap.sh's short lane (4 GB, at most 10 minutes: an
# overrun is killed, exit 88). The report is ~/.local/state/gen3ai/ladder_drift_weekly.json and the same text as
# .txt beside it (--report FILE moves it); the downloads live in $GEN3AI_DRIFT_CACHE (default
# ~/.cache/gen3ai/ladder_drift). EXIT: 0 clean, 1 drift (the report names it), 2 no replays or a bad invocation,
# 88 overrun. A drift REVOKES the ladder's green (main.ladder_guard); a clean run never grants one.
#
# No timer is installed by this script or anything else in the repo: the owner decides (the design doc holds the
# proposed unit).
set -u
# shellcheck source=_common.sh
source "$(dirname "${BASH_SOURCE[0]}")/_common.sh"

usage() { sed -n '3,24s/^# \{0,1\}//p' "${BASH_SOURCE[0]}"; }
case "${1:-}" in
    -h|--help) usage; exit 0 ;;
    run|print) mode="$1"; shift ;;
    *) usage >&2; exit 2 ;;
esac

root="$(ops_repo_root)"
py="$(ops_python)"
export PYTHONPATH="$root/src" CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1
cpus="$("$py" -m utils.core_split agent-cpus)" || { echo "ladder_drift_weekly: cannot read the agent cores" >&2; exit 2; }
cache="${GEN3AI_DRIFT_CACHE:-${XDG_CACHE_HOME:-$HOME/.cache}/gen3ai/ladder_drift}"
cmd=("$root/scripts/ops/mem_cap.sh" --name ladder-drift --max-s 600 4
     nice -n 19 taskset -c "$cpus" "$py" "$root/src/main/ladder_drift_scan.py" --weekly --cache "$cache" "$@")
if [ "$mode" = print ]; then
    printf '%q ' "${cmd[@]}"; printf '\n'
    exit 0
fi
mkdir -p "$cache"
exec "${cmd[@]}"
