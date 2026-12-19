#!/usr/bin/env bash
# master.sh: the rest of the lease window, in the orchestrator's priority order (message of 2026-12-18 ~11:45):
#   1. the X45 collect cells at the default buckets (env steps/s; pool 20 ABBA, pool 5 AB)
#   2. the X14 throughput A/B (ABBA)            -- ranks ABOVE the extra finer-bucket cells
#   3. the extra finer-bucket collect cells (off, on, off: the 2nd off is the WARM-cache startup read)
# Nothing starts after its cutoff: the lease expires 2026-12-19 01:01 and must be released before then.
B=/home/goodlad/gen3ai_archive/tput_2026-12-18/bin
L=/home/goodlad/gen3ai_archive/tput_2026-12-18/logs
before() { [ "$(date +%s)" -lt "$(date -d "$1" +%s)" ]; }
echo $$ > "$L/master.pid"
echo "[master] start $(date '+%F %T')" >> "$L/master.log"
# (the default-bucket collect cells finished 13:41:55; relaunched 13:4x after the unpinned X14 off_r1 was stopped)
for CELL in off_r1 on_r1 on_r2 off_r2; do
  before "2026-12-18 22:30" || { echo "[master] X14 $CELL NOT STARTED: past the 22:30 cutoff" >> "$L/master.log"; break; }
  "$B/x14_queue.sh" "$CELL"; RC=$?; echo "[master] x14 $CELL rc=$RC $(date '+%F %T')" >> "$L/master.log"
  [ $RC -eq 0 ] || break
done
for CELL in p20f_off_r1 p20f_on_r1 p20f_off_r2; do
  before "2026-12-18 23:00" || { echo "[master] $CELL NOT STARTED: past the 23:00 cutoff" >> "$L/master.log"; break; }
  "$B/x45_collect.sh" "$CELL"; RC=$?; echo "[master] collect $CELL rc=$RC $(date '+%F %T')" >> "$L/master.log"
  [ $RC -eq 0 ] || break
done
echo "[master] DONE $(date '+%F %T')" >> "$L/master.log"
