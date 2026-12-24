#!/bin/bash
# Counts only: one line per change of the recorded-cell counts (time, heldout pass1, heldout pass2, p72 pass1, p72 pass2).
W=/home/goodlad/gen3ai_archive/h2_xcal; last=""
c() { local n; n=$(grep -c '^\[h2h\] batch ' "$1" 2>/dev/null); echo "${n:-0}"; }
for i in $(seq 17280); do   # at most 6 days
    now="$(c $W/pass1_heldout72_hpfix/run.log) $(c $W/leg_heldout72_hpfix/run.log) $(c $W/pass1_p72/run.log) $(c $W/leg_p72/run.log)"
    [ "$now" != "$last" ] && { echo "$(date '+%F %T') $(date +%s) $now" >> $W/ticks.tsv; last=$now; }
    [ -f $W/leg_heldout72_hpfix/read.json ] && [ -f $W/leg_p72/read.json ] && break
    sleep 30
done
