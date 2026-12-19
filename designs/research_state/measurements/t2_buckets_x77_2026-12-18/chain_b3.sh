#!/usr/bin/env bash
# After the neutrality cells (whatever their outcome: the arms do not depend on them): the third bucket set's two arms.
set -u
OUT=/home/goodlad/gen3ai_archive/buckets_2026-12-18
echo $$ > "$OUT/chain_b3.pid"
Q=$(cat "$OUT/chain_neutrality.pid")
timeout 9000 bash -c "while [ -d /proc/$Q ]; do sleep 5; done" || { echo "[chain-b3] HOLD: the neutrality queue is still alive after 9000 s" | tee -a "$OUT/queue.log"; exit 3; }
grep -q "QUEUE DONE" "$OUT/queue.log" || { echo "[chain-b3] HOLD: the arms queue did not finish" | tee -a "$OUT/queue.log"; exit 3; }
[ "$(date +%s)" -lt "$(date -d '2026-12-18 22:30:00' +%s)" ] || { echo "[chain-b3] HOLD: past 22:30, the third bucket set is not started" | tee -a "$OUT/queue.log"; exit 3; }
exec "$OUT/bin/arms_queue_v3.sh" b3_r1 b3_r2
