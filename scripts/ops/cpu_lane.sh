#!/usr/bin/env bash
#
# cpu_lane.sh — run ONE command so that neither it nor anything it starts can open the NVIDIA driver (/dev/nvidia*,
# /dev/dri), enforced by the kernel (utils.cpu_lane: a Landlock domain, no root). CUDA_VISIBLE_DEVICES="" alone does not do that.
#
# USAGE
#   scripts/ops/cpu_lane.sh <cmd> [args...]
#
# The command replaces this process: same pid, process group, nice, affinity, environment and exit status. Exit 84 = the lane
# could not be put in force and the command did NOT run; 127 = no such command. `mem_cap.sh` already does this for a job
# whose CUDA_VISIBLE_DEVICES hides every GPU, and `main.anchors` for every peer: use this one for a CPU command under
# neither, and in front of a supervisor that runs a pin older than the lane (every descendant inherits it).
set -u
# shellcheck source=_common.sh
source "$(dirname "${BASH_SOURCE[0]}")/_common.sh"

case "${1:-}" in
    -h|--help) sed -n '3,13s/^# \{0,1\}//p' "${BASH_SOURCE[0]}"; exit 0 ;;
esac
exec "$(ops_python)" -I -S "$(ops_repo_root)/src/utils/cpu_lane.py" -- "$@"
