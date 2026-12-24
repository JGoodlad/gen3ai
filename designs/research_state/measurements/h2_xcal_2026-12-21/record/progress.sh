#!/bin/bash
# H2 XCAL progress: COUNTS and state only, never a score. Cells = "[h2h] batch" lines that are not skips, counted (never
# printed) in the run.logs of both engines. The count of record is rows_check.py's (the ledger's).
W=${1:-/home/goodlad/gen3ai_archive/h2_xcal}
n() { local k; k=$(cat "$@" 2>/dev/null | grep '^\[h2h\] batch ' | grep -vc 'skipped$'); echo "${k:-0}"; }
for l in heldout72_hpfix p72 forum72; do
    t=168; w=21; [ $l = forum72 ] && { t=343; w=63; }
    echo "$l: pass 1 $(n $W/pass1_$l/run.log $W/tail_pass1_$l/run.log) of $w cells, pass 2 $(n $W/leg_$l/run.log $W/tail_pass2_$l/run.log) of $((t - w)); counted: $([ -f $W/leg_$l/read.json ] && echo yes || echo no)"
done
tail -n 10 $W/status
