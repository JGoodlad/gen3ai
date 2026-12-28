#!/usr/bin/env bash
# launch_driver.sh's ORDER of work, its caps, its stops and every HOLD, with the heavy steps stood in:
#   rehearse_flow.sh <scratch dir> [<scenario> ...]  > rehearse_flow.log        CPU, about three minutes
# Stood in: the lease, the launcher (a dry run prints the committed real one; a launch writes a final and its record), the guards' verdicts,
# the games (reports with chosen leads). Real: the driver's flow, argv filling, the registered dry-run lines, the caps, the archive copies,
# the arming of the manifests, the rule's decisions, the go file. Part 2 runs the driver's real watcher on a stand-in launcher.
set -u
S=$1; shift; HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd); WT=$(git -C "$HERE" rev-parse --show-toplevel)
ONLY=" $* "; REAL=/home/goodlad/miniconda3/envs/gen3ai_torch28/bin/python3; export OMP_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=""
setup() {  # <name>: a scratch world, the driver sourced into it
  D=$S/$1; mkdir -p "$D/models" "$D/w" "$D/read/designs/research_state/measurements"
  export GROW1_MODELS=$D/models GROW1_W=$D/w GROW1_STUDENTS=$D/students GROW1_READ_DIR=$D/read GROW1_SETTLE_S=0 GROW1_POLL_S=1 GROW1_LIVE_S=1
  [ -e "$D/read/src" ] || { ln -s "$WT/src" "$D/read/src"; cp -r "$HERE" "$D/read/designs/research_state/measurements/"
                            ln -s "$HERE/../g1_refcal_2026-12-19" "$D/read/designs/research_state/measurements/"; }
  . "$HERE/launch_driver.sh"; MAIN=$WT; TOKF=/dev/null; OWNER=rehearsal; CLK=$D/clock; [ -f "$CLK" ] || echo 0 > "$CLK"
  cat > "$D/py" <<PY
#!/usr/bin/env bash
case "\$*" in
  *--dry-run*) case "\$*" in *run-name\ rb_grow1a*) f=dryrun_stage_a_s5501.txt;; *run-name\ rb_grow1b*) f=dryrun_leg_b_on_the_cells_files.txt;; *run-name\ rb_grow1c*) f=dryrun_leg_c_on_the_cells_files.txt;; *) f=dryrun_leg_a2_on_the_cells_files.txt;; esac
    n=\$(echo "\$*" | sed 's/.*_s550\([123]\).*/\1/'); sed "s|<scratch>|$D/models|; s|s5501|s550\$n|g" "$HERE/\$f"; exit 0;;
  *online_teacher\ handover*) n=\$(echo "\$*" | sed 's/.*_s550\([123]\).*/\1/'); case " \${HOLD_AT:-} " in *" \$n "*) exit 11;; esac; exit 0;;
  *online_teacher\ status*) [ "\${EXTRA:-}" = plateau ] && { echo "  STOP: plateau"; exit 0; }; echo "  CONTINUE: a stand-in"; exit 10;;
esac
exec "$REAL" "\$@"
PY
  chmod +x "$D/py"; PY=$D/py
}
stand_ins() {  # $LEG_S seconds a launch, $LEADS "cross=x,y,z ...", $EXIT_AT "leg:n:code"
  leased() { return 0; }
  date() { if [ "${1:-}" = +%s ]; then cat "$CLK"; else command date "$@"; fi; }
  guard() { return 0; }
  start_launcher() { local r T; r="$MODELS/$(run_of "$1" "$2")"; T=$(( $(target_of "$AF") + 50 )); mkdir -p "$r/checkpoints"; echo "x x child 0: x" > "$W/$1_s$2.childargv.txt"
    echo $(( $(cat "$CLK") + LEG_S )) > "$CLK"
    case " ${EXIT_AT:-} " in *" $1:$2:"*) return "$(echo " ${EXIT_AT} " | sed "s/.* $1:$2:\([0-9]*\) .*/\1/")";; esac
    echo "$1 $2 $T" > "$r/final_model.zip"; echo "{\"num_timesteps\": $T}" > "$r/final_model.json"; echo '{}' > "$r/model_config.json"
    echo "{\"num_timesteps\": $T, \"cli_args\": {\"seed\": 550$2}}" > "$r/metadata.json"
    case " ${PLATEAU_AT:-} " in *" $1:$2 "*) echo 9000000 > "$W/$1_s$2.plateau"; cp "$r/final_model.zip" "$r/checkpoints/checkpoint_9000000_steps.zip"; echo '{"num_timesteps": 9000000}' > "$r/checkpoints/checkpoint_9000000_steps.json"; return 9;; esac; }
  play() { local l; l=$(echo " $LEADS " | sed "s/.* $1=\([^ ]*\) .*/\1/"); mkdir -p "$3/$2"; echo $(( $(cat "$CLK") + 1500 )) > "$CLK"
    ( cd "$READ_DIR/$REL" && "$REAL" -c 'import json, sys, grow1_rule as R
k, leg, leads, out = sys.argv[1:]
rows, refs, bad = R.registered(k)
assert not bad, bad
json.dump([r for r in R.fake(k, [float(x) for x in leads.split(",")], refs, rows) if r["leg"] == leg][0], open(out, "w"))' "$1" "$2" "$l" "$3/$2/report.json" ); }
}
show() { sed 's/python -m main.launcher.*\.\.\. to/… to/' "$D/w/driver.status" | cut -d' ' -f3- | sed "s|$S|<scratch>|g" | cut -c1-230; }
flow() {  # <name> <command...>: one scenario; the settings are in the environment
  local n=$1; shift
  case "$ONLY" in "  ") ;; *" $n "*) ;; *) return;; esac
  ( setup "$n"; stand_ins; "$@" ); echo "== $n: exit $?"; D=$S/$n; show; : > "$D/w/driver.status"
}
go_file() { printf 'OWNER-YES-STAGE-B: a stand-in for the rehearsal\ngate_a_sha256: %s\n' "$(sha256sum "$(gate_a)" | cut -d' ' -f1)" > "$D/go.txt"; }
b_after_a() { stage_a; go_file; go_b "$D/go.txt"; stage_b; }
export LEG_S=12000
LEADS="a1=0 a=-0.5,-0.5,-0.5 b1=0 b=2,2,2" flow whole b_after_a
LEADS="a1=0 a=-0.5,-0.5,-0.5 b1=0 b=2,2,2" flow whole b_after_a                                            # the same command again: nothing starts
LEADS="a1=-6" flow stop_at_the_first_look stage_a
LEADS="a1=0 a=-2,-2,-2 a2=-2,-2,-2" flow second_leg_then_stop stage_a
LEADS="a1=0 a=-2,-2,-2 a2=0,0,0 b1=-5" flow second_leg_then_go_then_b_stops b_after_a
LEADS="a1=0 a=1,1,1 a2=1,1,1" HOLD_AT=2 flow a_handover_hold_is_a_second_leg stage_a
LEADS="a1=0 a=0,0,0" PLATEAU_AT=a:1 flow plateau_ends_a_student_early stage_a
LEADS="a1=0 a=-2,-2,-2" LEG_S=17000 flow stage_a_cap stage_a
LEADS="a1=0 a=0,0,0 b1=0 b=0,0,0" LEG_S=39000 flow experiment_cap b_after_a
LEADS="a1=0" EXIT_AT="a:2:10" flow a_launcher_that_fails stage_a
LEADS="a1=0" EXIT_AT="a:2:10" flow a_launcher_that_fails stage_a                                           # again: the run dir has no end record
refuse_b() { stage_a; ( go_b "" ); ( go_b "$D/none" ); go_file; ( sed -i 's/^gate.*/gate_a_sha256: 0/' "$D/go.txt"; go_b "$D/go.txt" )
             go_file; ( sed -i '1s/.*/yes/' "$D/go.txt"; go_b "$D/go.txt" ); }
LEADS="a1=0 a=0,0,0" flow stage_b_without_its_own_yes refuse_b
no_gate() { printf 'OWNER-YES-STAGE-B: a stand-in for the rehearsal\n' > "$D/go.txt"; go_b "$D/go.txt"; }
LEADS="" flow stage_b_before_gate_a no_gate

# ---- part 2: the real watcher, launch and end path on a stand-in launcher whose child stays 60 s; one guard refuses at a time
watched() {  # <name> <guard that refuses> [<extra>]
  local n=watch_$1; case "$ONLY" in "  ") ;; *" $n "*) ;; *) return;; esac
  ( setup "$n"; leased() { return 0; }; dry() { :; }; BAD=$2; export EXTRA=${3:-}
    guard() { if [ "$1" = "$BAD" ]; then echo "PROBLEM: a stand-in refusal of '$1'"; return 3; fi; return 0; }
    fits() { WALL=100; [ "$EXTRA" != wall ] || WALL=3; }
    start_launcher() { local r="$MODELS/rb_grow1a_s5501"; mkdir -p "$r/checkpoints" "$r/tb"
      for f in final_model.json checkpoints/checkpoint_5000000_steps.json; do echo '{"num_timesteps": 20000050}' > "$r/$f"; done
      echo x > "$r/final_model.zip"; echo y > "$r/checkpoints/checkpoint_5000000_steps.zip"; echo '{}' > "$r/model_config.json"; echo '{"num_timesteps": 20000050, "cli_args": {"seed": 5501}}' > "$r/metadata.json"
      CHILD_FILE=$D/child launch "$1" "$2" "$3" bash -c 'python3 -c "import time; time.sleep(60)" & c=$!; trap "kill $c; wait; exit 0" TERM; echo "Child PID $c started"; echo "T2 up in 1s"; echo $c > "$CHILD_FILE"; wait'; return "$RC"; }
    leg a 1 ); echo "== $n: exit $?"; D=$S/$n; show; pid=$(cat "$D/child"); echo "   its child $([ -d "/proc/$pid" ] && echo STILL RUNS || echo is gone)"; }
watched a_bad_start starts
watched a_missing_line lines
watched a_wrong_record record
watched a_bad_row live
watched past_its_wall none wall
watched the_stop_measure none plateau
printf 'REHEARSED\n'
