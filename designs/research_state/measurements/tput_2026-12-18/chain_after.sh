#!/usr/bin/env bash
# chain_after.sh <pid> <cmd...>: wait (bounded, 3 h) for <pid> to leave, then exec <cmd>.
PID=$1; shift
END=$((SECONDS + 10800))
while [ -d /proc/$PID ] && [ $SECONDS -lt $END ]; do sleep 10; done
[ -d /proc/$PID ] && { echo "chain_after: $PID still alive after 3 h -- not starting $*"; exit 4; }
exec "$@"
