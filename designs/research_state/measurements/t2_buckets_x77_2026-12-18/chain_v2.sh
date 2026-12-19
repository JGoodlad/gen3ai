#!/usr/bin/env bash
# Hand the queue over from v1 to v2 after off_r1: v1 HOLDs at on_r1 on a placeholder run dir (its own guard); this waits for
# v1's PID (bounded), requires off_r1 rc=0, removes the EMPTY placeholder and becomes v2 for the remaining cells.
set -u
OUT=/home/goodlad/gen3ai_archive/buckets_2026-12-18
echo $$ > "$OUT/chain.pid"
V1=$(cat "$OUT/queue.pid")
timeout 3200 bash -c "while [ -d /proc/$V1 ]; do sleep 5; done" || { echo "[chain] HOLD: v1 still alive after 3200 s" | tee -a "$OUT/queue.log"; exit 3; }
grep -q "off_r1 rc=0" "$OUT/queue.log" || { echo "[chain] HOLD: off_r1 did not end rc=0" | tee -a "$OUT/queue.log"; exit 3; }
rmdir "$OUT/runs/rb_buckets_on_r1_s9182" || { echo "[chain] HOLD: the placeholder is not an empty dir" | tee -a "$OUT/queue.log"; exit 3; }
echo "[chain] v1 ended after off_r1; v2 takes on_r1 on_r2 off_r2 $(date '+%F %T')" | tee -a "$OUT/queue.log"
exec "$OUT/bin/arms_queue_v2.sh" on_r1 on_r2 off_r2
