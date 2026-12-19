#!/usr/bin/env bash
# After the arms: wait for the arms queue's PID (bounded), require its QUEUE DONE line, then run the neutrality cells.
set -u
OUT=/home/goodlad/gen3ai_archive/buckets_2026-12-18
echo $$ > "$OUT/chain_neutrality2.pid"
Q=$(cat "$OUT/chain_b3.pid")
timeout 9000 bash -c "while [ -d /proc/$Q ]; do sleep 5; done" || { echo "[chain-n] HOLD: the arms queue is still alive after 6000 s" | tee -a "$OUT/queue.log"; exit 3; }
[ "$(grep -c "QUEUE DONE" "$OUT/queue.log")" -ge 1 ] || { echo "[chain-n] HOLD: the arms queue did not finish" | tee -a "$OUT/queue.log"; exit 3; }
exec "$OUT/bin/neutrality_queue.sh" off_a on_a off_b on_b b3_a
