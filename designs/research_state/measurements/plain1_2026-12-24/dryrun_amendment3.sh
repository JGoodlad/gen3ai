#!/usr/bin/env bash
# Amendment 3's check, CPU only, nothing created under models/:  dryrun_amendment3.sh <scratch dir>  > dryrun_amendment3.log
# Sources launch_driver.sh and holds every dry run the driver can issue to the driver's OWN lists (WANT_ALL, WANT_P1):
#   phase 1, seeds 5301-5303 (the registered argvs); phase 2 and resume of 5301 at the paths the driver types (no run dir exists
#   yet: how far they go), and the same two argvs on the driver rehearsal's stand-in run (its own 8,000-step run at the pin).
# Then stamp_problems on that stand-in (it ran at the pin) and on copies with one stamp changed or a sidecar missing.
set -u
S=$1; HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd); mkdir -p "$S"
. "$HERE/launch_driver.sh"
STAND=/home/goodlad/.cache/gen3ai/plain1_driver_rehearsal/models/rb_plain1_s5301
CPUS=$(PYTHONPATH=$MAIN/src "$PY" -m utils.core_split agent-cpus)
n=0; bad=0
check() { n=$((n + 1)); if [ "$1" = 0 ]; then echo "PASS  $2"; else echo "FAIL  $2"; bad=$((bad + 1)); fi; }
dry() {  # <name> <launcher args...>: the driver's own dry run (nice 0, the card visible, the lease's token file; it creates nothing
  # and runs no GPU work), on the agent cores; prints the exit code. A hidden card or nice 19 is refused by the launcher for a cuda launch
  local name=$1; shift
  ( cd "$MAIN" && env -u CUDA_VISIBLE_DEVICES -u GEN3AI_MODELS_DIR GEN3AI_GPU_LEASE_TOKEN_FILE=/home/goodlad/.claude/jobs/gpu_lease_training.token \
      PYTHONPATH="$MAIN/src" taskset -c "$CPUS" timeout 600 "$PY" -m main.launcher --dry-run "$@" ) > "$S/$name.txt" 2>&1
  echo $?
}
refusals() { grep -E '✗ REFUSED' "$1" | grep -v -F -- '✗ DRY RUN' | sed 's/^ *//' | cut -c1-160; }
only_disk() {  # <file>: 0 when the stand-in's one refusal is its disk line (its 4,000-step checkpoints to 100M), as expected
  local r; r=$(refusals "$1"); [ "$(printf '%s\n' "$r" | grep -c .)" = 1 ] && printf '%s' "$r" | grep -q '^disk space'
}
wants() {  # <file> <list name>: the missing lines of that list, one a line
  local f=$1 w; local -n L=$2
  for w in "${L[@]}"; do grep -qF -- "$w" "$f" || echo "$w"; done
}

echo "== phase 1: the registered argvs"
for SEED in $SEEDS; do
  rc=$(dry p1_s$SEED $(cat "$REG/argv_plain1_s$SEED.txt"))
  miss=$( { wants "$S/p1_s$SEED.txt" WANT_ALL; wants "$S/p1_s$SEED.txt" WANT_P1; } )
  check $(( rc != 0 || ${#miss} != 0 )) "phase 1 s$SEED: dry run exit $rc, every line of WANT_ALL and WANT_P1 printed${miss:+ (missing: $miss)}"
done
miss=$(wants "$REG/dryrun_plain1.txt" WANT_P1)
check $(( ${#miss} == 0 )) "the registered dry run of 2026-12-24 (main's config then had 32 recipe knobs) now fails WANT_P1 (missing: $miss)"

P2=(--restart-interval-hours 6 --pin-commit "$PIN" --steps 100000000 --device cuda --log-level periodic)
echo "== phase 2 and resume at the driver's own paths (no run dir yet)"
rc=$(dry p2_s5301_realpath "${P2[@]:0:4}" --model models/rb_plain1_s5301/final_model.zip "${P2[@]:4}")
echo "      phase 2 s5301: exit $rc; last lines:"; grep -v '^\s*$' "$S/p2_s5301_realpath.txt" | tail -3 | sed 's/^/        /' | cut -c1-200
rc=$(dry r_s5301_realpath "${P2[@]:0:4}" --model models/rb_plain1_s5301/checkpoints/checkpoint_7000000_steps.zip --steps 50000000 --device cuda --log-level periodic)
echo "      resume s5301: exit $rc; last lines:"; grep -v '^\s*$' "$S/r_s5301_realpath.txt" | tail -3 | sed 's/^/        /' | cut -c1-200

echo "== phase 2 and resume on the stand-in run (the rehearsal's, at the pin)"
rc=$(dry p2_s5301_standin "${P2[@]:0:4}" --model "$STAND/final_model.zip" "${P2[@]:4}")
miss=$(wants "$S/p2_s5301_standin.txt" WANT_ALL); only_disk "$S/p2_s5301_standin.txt"; od=$?
check $(( ${#miss} != 0 || od != 0 )) "phase 2 on the stand-in: dry run exit $rc, WANT_ALL printed${miss:+ (missing: $miss)}, its one refusal the stand-in's disk line: $(refusals "$S/p2_s5301_standin.txt" | tr '\n' '|')"
rc=$(dry r_s5301_standin "${P2[@]:0:4}" --model "$STAND/checkpoints/checkpoint_4000_steps.zip" --steps 50000000 --device cuda --log-level periodic)
miss=$(wants "$S/r_s5301_standin.txt" WANT_ALL); r=$(refusals "$S/r_s5301_standin.txt")
check $(( ${#miss} != 0 || (rc != 0 && ${#r} != 0 && $(only_disk "$S/r_s5301_standin.txt"; echo $?) != 0) )) "resume on the stand-in: dry run exit $rc, WANT_ALL printed${miss:+ (missing: $miss)}, refusals: ${r:-none}"
for f in p2_s5301_standin r_s5301_standin; do
  c=$(grep -c -E '[0-9]+ of [0-9]+ (RECIPE knob|ARCH-surface key)' "$S/$f.txt")
  echo "      $f prints $c count line(s) computed from main's config; the driver checks none on phase 2 or resume"
done

echo "== stamp_problems ($STAMP)"
z=$(stamp_problems "$STAND"); check ${#z} "the stand-in (trained at the pin) records the pin's stamp on all three keys${z:+: $z}"
for k in recipe arch; do
  rm -rf "$S/stamp_$k"; mkdir -p "$S/stamp_$k"; cp "$STAND/metadata.json" "$STAND/model_config.json" "$S/stamp_$k/"
  "$PY" -c 'import json,sys; p=sys.argv[1]+"/metadata.json"; m=json.load(open(p)); m["cli_args"][sys.argv[2]+"_source"]="production_config@d22145ff7843"; json.dump(m,open(p,"w"))' "$S/stamp_$k" "$k"
  z=$(stamp_problems "$S/stamp_$k"); check $(( ${#z} == 0 )) "metadata.json cli_args.${k}_source set to main's blob is refused: $z"
done
rm -rf "$S/stamp_mc"; mkdir -p "$S/stamp_mc"; cp "$STAND/metadata.json" "$STAND/model_config.json" "$S/stamp_mc/"
"$PY" -c 'import json,sys; p=sys.argv[1]+"/model_config.json"; m=json.load(open(p)); m["arch_source"]="arch_flags"; json.dump(m,open(p,"w"))' "$S/stamp_mc"
z=$(stamp_problems "$S/stamp_mc"); check $(( ${#z} == 0 )) "model_config.json arch_source changed is refused: $z"
rm -rf "$S/stamp_none"; mkdir -p "$S/stamp_none"; cp "$STAND/model_config.json" "$S/stamp_none/"
z=$(stamp_problems "$S/stamp_none"); check $(( ${#z} == 0 )) "a run without metadata.json is refused (fails closed): $z"
echo "$((n - bad)) of $n PASS"
[ "$bad" = 0 ]
