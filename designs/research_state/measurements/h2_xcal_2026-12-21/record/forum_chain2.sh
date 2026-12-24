#!/bin/bash
# After engine 2's p72 (pid $1) ends: join forum72 from the far end (Amendment 3), if p72 is counted and engine 1 has started
# forum72's pass 1 (waits at most 6 h for that line). forum_engine2.sh holds the lease / live-run refusals and the stop rules.
W=/home/goodlad/gen3ai_archive/h2_xcal
say() { echo "$(date '+%F %T') chain2 $*" >> "$W/status"; }
for i in $(seq 8640); do [ -d /proc/$1 ] || break; sleep 10; done
[ -f $W/leg_p72/read.json ] || { say "engine 2 does NOT join forum72: p72 is not counted"; exit 3; }
for i in $(seq 2160); do grep -q "engine1 forum72 pass 1 starts" $W/status && break; sleep 10; done
grep -q "engine1 forum72 pass 1 starts" $W/status || { say "engine 2 does NOT join forum72: engine 1 never started it"; exit 3; }
[ -e $W/engine2.stop ] && { say "engine 2 does NOT join forum72: a stop file is set"; exit 3; }
sleep 120    # engine 1's play is planned before the tail asks for cells
$W/forum_engine2.sh; say "forum72: engine 2 chain ends, exit $?"
