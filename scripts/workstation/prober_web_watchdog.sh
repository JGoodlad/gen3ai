#!/usr/bin/env bash
#
# Restart the prober web service when the code it is RUNNING no longer matches the repo, or when
# it has stopped answering its health check.
#
# WHY THIS EXISTS, precisely. `Restart=always` in gen3ai-prober-web.service covers a process that
# DIES. It does not cover the failure this watchdog is for, because in that failure nothing dies:
# Jinja reloads a changed template from disk while Python cannot reload a changed module, so a
# long-lived server drifts into serving NEW templates against OLD code. Measured 2026-08-18: a
# service up 5 days returned HTTP 500 on every `/battle` for a fresh run — the template asked for
# a key the running `session.py` predated — while systemd reported it perfectly healthy and the
# tunnel in front of it reported it up. `auto_reload` is now off (so the hybrid cannot form), and
# this closes the other half: a pinned process must not stay pinned to a revision nobody is
# running any more.
#
# THE COMPARISON is the process's own revision (`/api/health` -> `revision`, captured at import)
# against the repo's HEAD. Not a file mtime: a `git status`, a rebuild, or a touched file changes
# mtimes without changing the code, and this must not restart on noise.
#
#   KNOWN LIMIT, stated rather than papered over: an UNCOMMITTED edit does not move HEAD, so it
#   does not trigger a restart. That is correct for this box — main is only ever advanced by a
#   commit (the worktree workflow forbids editing the main checkout), so HEAD is the real signal —
#   but anyone hand-editing files under the service must still restart it themselves.
#
# It DEFERS while a job is running: `falsify_scan` and `calibration` are minutes of Node re-rolls,
# and a restart kills them. A deferred restart is retried on the next tick; the code is stale
# either way, and silently discarding a probe someone is waiting on is the worse trade.
#
# IT ALSO RESTARTS A SERVICE THAT IS UP BUT NOT ANSWERING. Measured 2026-12-20: the process sat at
# its fd limit for 80 minutes, alive (so `Restart=always` never fired) and unreachable, and this
# script, which then restarted only on stale code, failed every tick on "health check
# unreachable" and did nothing. `/api/health` is exempt from the app's admission bound, so it
# answers under any load the app sheds; when it does not, the event loop itself is wedged and a
# restart is the remedy. The rule: UNHEALTHY_TICKS consecutive failed ticks, then a restart, then
# a BACKOFF before the next one (BACKOFF_BASE_S doubling to BACKOFF_MAX_S), so a service that
# cannot come up healthy is restarted a few times a day, not every tick. The backoff is forgotten
# once the service has stayed healthy past it. A health restart does not wait for a running job:
# there is no health response to read the job count from.
#
# Usage:  prober_web_watchdog.sh [--dry-run]     (--dry-run restarts nothing and records nothing)
# Exit:   0 = nothing to do, or restarted successfully; 1 = a check failed (see stderr).
set -uo pipefail

REPO="${GEN3AI_REPO:-/home/goodlad/dev/gen3ai}"
HEALTH_URL="${GEN3AI_PROBER_HEALTH:-http://127.0.0.1:6008/api/health}"
UNIT="${GEN3AI_PROBER_UNIT:-gen3ai-prober-web.service}"
# A seam so the decision logic can be tested without a real unit — the tests stub this with a
# script that records its arguments. Untested, this file is a shell script nobody runs by hand
# guarding against a failure that already went unnoticed for five days.
SYSTEMCTL="${GEN3AI_SYSTEMCTL:-systemctl}"
# Consecutive failed health checks before a restart (the timer ticks every 2 minutes).
UNHEALTHY_TICKS="${GEN3AI_WATCHDOG_UNHEALTHY_TICKS:-3}"
# After a health restart, the earliest the next one may happen: base, doubling, capped.
BACKOFF_BASE_S="${GEN3AI_WATCHDOG_BACKOFF_BASE_S:-600}"
BACKOFF_MAX_S="${GEN3AI_WATCHDOG_BACKOFF_MAX_S:-7200}"
# "fails restarts next_ok": consecutive failed ticks, health restarts in this unhealthy spell,
# and the epoch second before which no further health restart is made.
STATE="${GEN3AI_PROBER_WATCHDOG_STATE:-${XDG_STATE_HOME:-$HOME/.local/state}/gen3ai/prober_watchdog.state}"
# Seams for the tests: the clock, and how long a restart is given to come up.
NOW="${GEN3AI_WATCHDOG_NOW:-$(date +%s)}"
VERIFY_TRIES="${GEN3AI_WATCHDOG_VERIFY_TRIES:-20}"
DRY_RUN=0
[ "${1:-}" = "--dry-run" ] && DRY_RUN=1

log() { echo "[prober-watchdog] $*"; }
die() { echo "[prober-watchdog] $*" >&2; exit 1; }

fails=0; restarts=0; next_ok=0
if [ -r "$STATE" ]; then
  read -r fails restarts next_ok <"$STATE" || true
  [[ "$fails" =~ ^[0-9]+$ && "$restarts" =~ ^[0-9]+$ && "$next_ok" =~ ^[0-9]+$ ]] \
    || { fails=0; restarts=0; next_ok=0; }
fi
save_state() {
  [ "$DRY_RUN" = "1" ] && return 0
  mkdir -p "$(dirname "$STATE")" && printf '%s %s %s\n' "$fails" "$restarts" "$next_ok" >"$STATE.tmp" \
    && mv "$STATE.tmp" "$STATE"
}

# A failed health check: count it, and once it has failed UNHEALTHY_TICKS ticks running, restart
# the unit (outside the backoff). Always exits: 0 only when the restart brought health back.
unhealthy() {
  local why="$1" delay i
  fails=$((fails + 1))
  if [ "$fails" -lt "$UNHEALTHY_TICKS" ]; then
    save_state
    die "$why (failed tick $fails of $UNHEALTHY_TICKS before a restart)"
  fi
  if [ "$NOW" -lt "$next_ok" ]; then
    save_state
    die "$why ($fails failed ticks; restart held by the backoff for another $((next_ok - NOW)) s)"
  fi
  if [ "$DRY_RUN" = "1" ]; then
    log "--dry-run: $why for $fails ticks; would restart $UNIT"
    exit 1
  fi
  restarts=$((restarts + 1))
  delay=$BACKOFF_BASE_S
  for ((i = 1; i < restarts && delay < BACKOFF_MAX_S; i++)); do delay=$((delay * 2)); done
  [ "$delay" -gt "$BACKOFF_MAX_S" ] && delay=$BACKOFF_MAX_S
  next_ok=$((NOW + delay)); fails=0
  save_state
  log "UNHEALTHY: $why for $UNHEALTHY_TICKS ticks; restarting $UNIT (restart $restarts of this spell; the next not before ${delay} s from now)"
  "$SYSTEMCTL" --user restart "$UNIT" || die "restart failed"
  for _ in $(seq 1 "$VERIFY_TRIES"); do
    sleep 1
    if curl -fsS --max-time 10 "$HEALTH_URL" >/dev/null 2>&1; then
      log "OK: health answers again"
      exit 0
    fi
  done
  die "restarted, but health still fails — check: journalctl --user -u $UNIT -n 50"
}

# The unit being inactive is NOT this script's problem: systemd's own Restart=always owns that,
# and restarting a unit that is deliberately stopped would fight the operator.
state=$("$SYSTEMCTL" --user is-active "$UNIT" 2>/dev/null || true)
if [ "$state" != "active" ]; then
  log "unit is '$state' — leaving it to systemd"
  exit 0
fi

health=$(curl -fsS --max-time 15 "$HEALTH_URL" 2>/dev/null) || unhealthy "health check unreachable at $HEALTH_URL"

read -r running jobs <<<"$(printf '%s' "$health" | python3 -c '
import json, sys
try:
    d = json.load(sys.stdin)
except Exception:
    print("unparseable 0"); raise SystemExit
print(d.get("revision", "unknown"), int(d.get("jobs_running", 0) or 0))
')"

# An older build predates the `revision` field entirely, and reports nothing. That IS staleness —
# by definition the running code is older than the code that added the field — so restart on it
# rather than treating a missing field as "fine".
if [ "$running" = "unparseable" ]; then
  unhealthy "health response could not be parsed"
fi

# Healthy. The failure streak ends here; the backoff is forgotten only once the service has stayed
# healthy past it, so a service that relapses soon after each restart still backs off.
if [ "$fails" -ne 0 ] || [ "$restarts" -ne 0 ]; then
  fails=0
  [ "$NOW" -ge "$next_ok" ] && { restarts=0; next_ok=0; }
  save_state
fi

head=$(git -C "$REPO" rev-parse HEAD 2>/dev/null) || die "cannot read HEAD in $REPO"

if [ "$running" = "$head" ]; then
  exit 0
fi

if [ "$running" = "unknown" ]; then
  log "running revision is 'unknown' (pre-watchdog build or not a checkout) — treating as stale"
fi

log "STALE: running ${running:0:12}, repo HEAD ${head:0:12}"

if [ "$jobs" -gt 0 ]; then
  log "deferring — $jobs job(s) running; a restart would kill them. Retrying next tick."
  exit 0
fi

if [ "$DRY_RUN" = "1" ]; then
  log "--dry-run: would restart $UNIT"
  exit 0
fi

log "restarting $UNIT"
"$SYSTEMCTL" --user restart "$UNIT" || die "restart failed"

# Confirm the replacement actually came up ON THE NEW REVISION. Without this the watchdog would
# report success for a process that crash-looped straight back to the old behaviour, which is the
# same class of "healthy from outside" failure it exists to catch.
for _ in $(seq 1 20); do
  sleep 1
  now=$(curl -fsS --max-time 10 "$HEALTH_URL" 2>/dev/null | python3 -c '
import json, sys
try: print(json.load(sys.stdin).get("revision", ""))
except Exception: print("")
' 2>/dev/null)
  if [ "$now" = "$head" ]; then
    log "OK: now serving ${head:0:12}"
    exit 0
  fi
done

die "restarted, but the service is not serving HEAD (${head:0:12}) — check: journalctl --user -u $UNIT -n 50"
