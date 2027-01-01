#!/usr/bin/env bash
# Q5-G: the read, whole (PREREG.md §6). Nothing trains.
#   launch.sh run <lease token file> <lease owner>     from a nice-0 shell, detached; the same command continues after a stop
#   launch.sh preflight <lease token file>             CPU: the checks that need no lease, the plan, the ledger scan, the load check
# It prints nothing of a game: $W/status holds times and exit codes, $W/look.log the tools' output (read neither run.log nor the
# eval ledger before the OUTCOME line). HOLD = a line in $W/status, exit 1, nothing further runs, the lease is not released.
set -u
MAIN=/home/goodlad/dev/gen3ai
PY=/home/goodlad/miniconda3/envs/gen3ai_torch28/bin/python3
REG=$MAIN/designs/research_state/measurements/q5n_equal_gpu_2027-01-01
X78=$MAIN/designs/research_state/measurements/x78_adv_filter_2026-12-25
PIN=15136b61634b667bb9da5ccc6647ff9265238829
PLAY_TREE=/home/goodlad/dev/gen3ai-worktrees/b1_look_pin
W=/home/goodlad/gen3ai_archive/q5g
CAP_S=7200               # no cross starts after 2 h of play; a cross is about 10 min (the first 21)
say() { printf '%s Q5G: %s\n' "$(date '+%F %T')" "$*" >> "$W/status"; }
hold() { say "HOLD: $*"; exit 1; }
cpu() { ( cd "$MAIN" && CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 PYTHONPATH="$MAIN/src" nice -n 19 taskset -c "$AC" "$MAIN/scripts/ops/cpu_lane.sh" "$PY" "$REG/q5g_look.py" "$@" ) >> "$W/look.log" 2>&1; }

preflight() {
  [ -s "$TOKF" ] || hold "no lease token file at $TOKF"
  [ "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)" = "$REG" ] || hold "run main's committed copy, $REG/launch.sh"
  [ -z "$(git -C "$MAIN" status --porcelain -- "$REG" "$X78" src/main/b1 2>/dev/null)" ] || hold "the registration, X78's tools or src/main/b1 differ from main's commit"
  [ "$(git -C "$PLAY_TREE" rev-parse HEAD 2>/dev/null)" = "$PIN" ] && [ -z "$(git -C "$PLAY_TREE" status --porcelain --untracked-files=no)" ] || hold "$PLAY_TREE is not a clean checkout of the play pin"
  [ ! -e "$HOME/.local/state/gen3ai/gpu_fault.json" ] || hold "the GPU-fault marker is present: never cleared by this script"
  if [ ! -f "$W/look/planned.ok" ]; then
    cpu plan --out "$W/look" || hold "the plan was refused (see $W/look.log)"
    cpu fresh --work "$W/look" || hold "a planned pair of files has already been played (see $W/look.log)"
    cpu load --work "$W/look" || hold "a file does not load at the play pin (see $W/look.log)"
    date '+%F %T' > "$W/look/planned.ok"
  fi
  say "PREFLIGHT OK"
}

run() {
  [ "$(nice)" = 0 ] || hold "this shell runs at nice $(nice)"
  # the user libraries must match the loaded kernel module until the next reboot; after it env.sh refuses and is not needed
  ENVF=/home/goodlad/.cache/gen3ai/nvidia_595.112.07/env.sh
  if [ "$(cat /sys/module/nvidia/version)" = 595.112.07 ]; then . "$ENVF" || hold "$ENVF refused"; fi
  nvidia-smi > /dev/null 2>&1 || hold "nvidia-smi fails in this shell"
  case "$(cd "$MAIN" && scripts/ops/gpu_lease.sh status 2>&1 | head -1)" in "LEASED: lease owner '$OWNER',"*) ;; *) hold "the GPU lease is not $OWNER's";; esac
  # one declared compile cache: without it every panel compiles again, 11 of its 14 minutes (X78's Amendment 2)
  mkdir -p "$W/compile_cache"
  local c t0; t0=$(date +%s)
  for c in gpu_30M steps_30M gpu_40M steps_40M gpu_50M yard; do
    [ -f "$W/look/$c/played" ] && { say "SKIP $c: played"; continue; }
    [ $(( $(date +%s) - t0 )) -le "$CAP_S" ] || hold "$c: past $CAP_S s of play"
    say "START $c"
    ( cd "$MAIN" && env -u CUDA_VISIBLE_DEVICES -u GEN3AI_MODELS_DIR GEN3AI_GPU_LEASE_TOKEN_FILE="$TOKF" PYTHONPATH="$MAIN/src" \
        GEN3AI_COMPILE_CACHE_DIR="$W/compile_cache" TORCHINDUCTOR_CACHE_DIR="$W/compile_cache" TRITON_CACHE_DIR="$W/compile_cache" \
        "$PY" "$REG/q5g_look.py" play --work "$W/look" --device cuda --only "$c" ) >> "$W/look.log" 2>&1 < /dev/null \
      || hold "$c was not played whole (see $W/look.log; the same command resumes it)"
    say "END $c, $(( $(date +%s) - t0 )) s so far"
  done
  [ -f "$W/look/result/verdict.json" ] || cpu decide --work "$W/look" || hold "not decided (see $W/look.log)"
  cpu recheck --work "$W/look" || hold "the recheck does not reproduce the verdict"
  say "OUTCOME $("$PY" -c 'import json,sys; d=json.load(open(sys.argv[1])); print(d["outcome"], d.get("per_game"))' "$W/look/result/verdict.json"); the lease is still held"
}

TOKF=${2:?usage: launch.sh run <token file> <owner> | preflight <token file>}
mkdir -p "$W"
AC=$(cd "$MAIN" && PYTHONPATH="$MAIN/src" "$PY" -m utils.core_split agent-cpus) || hold "no agent cores"
case "$1" in
  preflight) preflight ;;
  run) OWNER=${3:?lease owner}; preflight; run ;;
  *) echo "usage: launch.sh run <token file> <owner> | preflight <token file>" >&2; exit 2 ;;
esac
