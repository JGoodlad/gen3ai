#!/usr/bin/env bash
#
# box_pause.sh — going to Windows and back: stop training with a clean save, say "SAFE TO REBOOT", and after the boot
# print how each stopped run goes on. A thin wrapper over src/main/ops/box_pause.py (its docstring holds the rules).
#
# USAGE
#   scripts/ops/box_pause.sh check     look only
#   scripts/ops/box_pause.sh stop      each training run saves and exits; then it says whether a reboot is safe
#   scripts/ops/box_pause.sh after     after the boot: each run, its newest sound save, the exact command; starts nothing
#
# The owner's name for it is `gen3ai-windows`. It never reboots, never uses root, never starts training.
set -u
# shellcheck source=_common.sh
source "$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")/_common.sh"

case "${1:-}" in
    -h|--help) sed -n '3,12s/^# \{0,1\}//p' "${BASH_SOURCE[0]}"; exit 0 ;;
esac
exec env CUDA_VISIBLE_DEVICES="" PYTHONPATH="$(ops_repo_root)/src" "$(ops_python)" -m main.ops.box_pause "$@"
