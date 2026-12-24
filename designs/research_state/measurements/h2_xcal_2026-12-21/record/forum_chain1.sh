#!/bin/bash
# After engine 1's current run (pid $1) ends: start forum72 on engine 1 (Amendment 3), if heldout72_hpfix is counted, no GPU
# lease is held and no run is live. A play stopped by a cell the other engine held (exit 4) is re-run, at most 3 times.
W=/home/goodlad/gen3ai_archive/h2_xcal; CODE=/home/goodlad/dev/gen3ai-worktrees/h2-cpu
export CUDA_VISIBLE_DEVICES="" PYTHONPATH=$CODE/src; PY=/home/goodlad/miniconda3/envs/gen3ai_torch28/bin/python3
say() { echo "$(date '+%F %T') chain1 $*" >> "$W/status"; }
for i in $(seq 8640); do [ -d /proc/$1 ] || break; sleep 10; done
cd $CODE || exit 2
[ -f $W/leg_heldout72_hpfix/read.json ] || { say "forum72 NOT started: heldout72_hpfix is not counted"; exit 3; }
$PY -m utils.core_split show | grep -q 'no training launcher or trainer is live' || { say "forum72 NOT started: a training run is live"; exit 3; }
scripts/ops/gpu_lease.sh status 2>&1 | grep -q '^LEASED' && { say "forum72 NOT started: a GPU lease is held"; exit 3; }
( n() { local k; k=$(cat "$@" 2>/dev/null | grep '^\[h2h\] batch ' | grep -vc 'skipped$'); echo "${k:-0}"; }; last=""
  for i in $(seq 17280); do now="$(n $W/pass1_forum72/run.log) $(n $W/tail_pass1_forum72/run.log) $(n $W/leg_forum72/run.log) $(n $W/tail_pass2_forum72/run.log)"
    [ "$now" != "$last" ] && { echo "$(date '+%F %T') $(date +%s) $now" >> $W/ticks_forum72.tsv; last=$now; }
    [ -f $W/leg_forum72/read.json ] && break; sleep 30; done ) &
for try in 1 2 3 4; do
    say "forum72: engine 1 start $try"
    $W/run_legs.sh forum72; e=$?
    [ $e = 4 ] && [ $try -lt 4 ] || break
    say "forum72: engine 1 exit 4; re-run in 10 minutes"; sleep 600
done
say "forum72: engine 1 chain ends, exit $e"
