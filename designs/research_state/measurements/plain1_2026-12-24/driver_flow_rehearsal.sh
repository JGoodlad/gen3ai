#!/usr/bin/env bash
# launch_driver.sh's ORDER of work with every heavy step faked:  driver_flow_rehearsal.sh <scratch dir>  > driver_flow_rehearsal.log
# Faked: the preflight, the lease, the dry run (dryrun_plain1_amendment3.txt, the real phase-1 dry run of Amendment 3, exit 0), the launch (writes a final at its target), the
# guards, the looks' outcomes. Real: phase order, skips, the registered dry-run lines, the wall caps, the stops and the HOLDs.
set -u
S=$1; HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd); REAL=/home/goodlad/miniconda3/envs/gen3ai_torch28/bin/python3
scenario() {  # <name> <outcome 50M> <outcome 100M> <seconds a leg> [resume]
  local D=$S/$1; rm -rf "$D"; mkdir -p "$D/models" "$D/w"
  ( export PLAIN1_MODELS=$D/models PLAIN1_W=$D/w CLK=$D/clock; . "$HERE/launch_driver.sh"
    printf '#!/bin/bash\ncase "$*" in *--dry-run*) cat %s; exit 0;; esac\nexec %s "$@"\n' "$HERE/dryrun_plain1_amendment3.txt" "$REAL" > "$D/py"; chmod +x "$D/py"; PY=$D/py
    preflight() { TC=0; }; leased() { return 0; }; O50=$2 O100=$3 LEG=$4 T=0
    date() { [ "${1:-}" = +%s ] && { cat "$CLK" 2>/dev/null || echo 0; } || command date "$@"; }
    launch() { local s=$1 p=$2 t; shift 2; t=$(echo "$*" | sed 's/.*--steps \([0-9]*\).*/\1/'); mkdir -p "$MODELS/rb_plain1_s$s/checkpoints"
               echo x > "$MODELS/rb_plain1_s$s/final_model.zip"; echo "{\"num_timesteps\": $((t + 40))}" > "$MODELS/rb_plain1_s$s/metadata.json"
               echo $(( $(cat "$CLK" 2>/dev/null || echo 0) + LEG )) > "$CLK"; RC=0; }
    guards() { echo ok > "$W/end_s$1_$2.weights.log"; say "GUARDS s$1 at $2: faked"; }
    look() { [ "$1" = 50M ] && OUTCOME=$O50 || OUTCOME=$O100; say "LOOK $1: $OUTCOME"; }
    main run tok own ); echo "== $1: exit $?"; sed 's/python -m main.launcher.*--steps/… --steps/' "$D/w/driver.status" | cut -d' ' -f3- | cut -c1-190
  if [ "${5:-}" = again ]; then
    echo "-- the same command again"; rm -f "$D/w/driver.status"
    ( export PLAIN1_MODELS=$D/models PLAIN1_W=$D/w; . "$HERE/launch_driver.sh"; preflight() { TC=0; }; look() { OUTCOME=AHEAD; [ "$1" = 50M ] && OUTCOME=CONTINUE; }
      main run tok own ); cut -d' ' -f3- "$D/w/driver.status" | cut -c1-190
  fi
}
scenario whole CONTINUE NOT-SEPARATED 24000 again
scenario stop50 "STOP: BEHIND-NOT-CLOSING" x 24000
scenario inconclusive INCONCLUSIVE x 24000
scenario too_slow CONTINUE x 31000
