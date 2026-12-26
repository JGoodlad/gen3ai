#!/usr/bin/env bash
# THE BROWSER RUN OF ONE BUILD, as one command (README "For developers").
#
#   src/main/assist/e2e/run_all.sh WORK [SCENES]
#
# WORK    a scratch folder of your own (logs, browser profiles, screenshots, the build cache, the test service's token
#         and saved games all go under it; nothing is written anywhere else)
# SCENES  all (default), or a comma list of: buttons fit trap views play lose p2 sub marked counter browser forfeit
#         forfeit_newer play_newer home home_newer lookback lookback_newer finished finished_newer notsaved notsaved_newer split split_newer
#         sets sets_newer marks marks_newer proof
#
# Every bench game is a TEST game (our own server is not Showdown): the add-on is set to "save other games too", and the
# service keeps them in WORK/other_games. STANDING CHECK: WORK/owner_games, the run's folder for the owner's games, is
# empty at the start (else it refuses to run) and must be empty at the end (else the run FAILS): nothing a bench plays may
# ever land where real games go. `notsaved` plays with the setting off, as the add-on comes.
#
# It builds the zip from the COMMITTED tree of this checkout (it refuses a dirty one: a zip is only ever what a commit
# says), unzips it, starts its OWN servers on 127.0.0.1 (a Showdown server, the add-on's service, and the forwarder
# that lets a test browser reach the service as 127.0.0.3, where the owner's save port does not listen), plays THAT
# zip in a real Chromium, and stops what it started, by PID. Each scene leaves its JSON verdict in WORK/logs and its
# screenshots in WORK/shots/<version>/<scene>: look at them. Exit 1 when a scene failed.
#
# `sets` and `sets_newer` play against a service of their OWN, started here WITH --set-table-for-test-servers (the bench's
# flag: the ladder set table answers for a game that is not on Showdown) on SETS_PORT (SERVICE_PORT + 1) and stopped here
# by PID once both have run; never the run's shared service, which runs without the flag, as the owner's does.
#
# Environment: SHOWDOWN_PORT (9741) and SERVICE_PORT (9381) for the run's own servers; ASSIST_PW, the folder that holds
# Playwright (node_modules and browsers); ASSIST_VENDOR, an earlier build's vendor/ort to take onnxruntime-web from.
# With servers of yours already listening on both ports (an earlier run left with KEEP_SERVERS=1) they are used, and left.
set -u
[ $# -ge 1 ] || { sed -n '2,24p' "$0"; exit 2; }
HERE=$(cd "$(dirname "$0")" && pwd)
W=$(cd "$HERE/../../../.." && pwd)
mkdir -p "$1" && WORK=$(cd "$1" && pwd)
ONLY=${2:-all}
SHOWDOWN_PORT=${SHOWDOWN_PORT:-9741}
SERVICE_PORT=${SERVICE_PORT:-9381}
SETS_PORT=${SETS_PORT:-$((SERVICE_PORT + 1))}
case "$SHOWDOWN_PORT $SERVICE_PORT $SETS_PORT" in *8000*|*8001*|*9371*|*9372*|*9721*|*9722*) echo "those ports are not a test's to use"; exit 2;; esac
PW=${ASSIST_PW:-$HOME/.cache/gen3ai/chrome_addon}
export PYTHONPATH=$W/src CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 CARGO_BUILD_JOBS=2
export PY=${GEN3AI_PYTHON:-/home/goodlad/miniconda3/envs/gen3ai_torch28/bin/python3}
export PLAYWRIGHT_BROWSERS_PATH=$PW/browsers NODE_PATH=$PW/pw/node_modules
export GEN3AI_ASSIST_TOKEN_FILE=$WORK/state/token GEN3AI_LIVE_HALT_FILE=$WORK/state/halt.json GEN3AI_ASSIST_CACHE=$WORK/addon_cache GEN3AI_ASSIST_GAMES_DIR=$WORK/owner_games
export GEN3AI_ASSIST_OTHER_GAMES_DIR=$WORK/other_games
mkdir -p "$WORK"/{state,logs,profiles,owner_games,other_games,addon_cache}
owner_files() { find "$GEN3AI_ASSIST_GAMES_DIR" -mindepth 1 | head -20; }
[ -z "$(owner_files)" ] || { echo "the run's owner folder $GEN3AI_ASSIST_GAMES_DIR is not empty (an earlier run left games there): look at them, then empty it"; owner_files; exit 2; }
cd "$W" || exit 2
# (low priority, on the cores an agent may use: the split has one owner)
LO="nice -n 19 taskset -c $("$PY" -m utils.core_split agent-cpus)"
listening() { ss -ltn 2>/dev/null | grep -q "$1 "; }
pid_on() { ss -ltnp 2>/dev/null | grep "$1 " | grep -o 'pid=[0-9]*' | head -1 | cut -d= -f2; }

# ---- the zip, from the committed tree
[ -z "$(git status --porcelain -- src/main/assist src/rust_sim data)" ] || { echo "the tree is not clean: commit first"; exit 2; }
V=$("$PY" -c "import json;print(json.load(open('src/main/assist/extension/manifest.json'))['version'])")
ZIP=$WORK/zip_$V
VENDOR=${ASSIST_VENDOR:-$PW/vendor/ort}
$LO "$PY" -m main.assist.build_browser $([ -d "$VENDOR" ] && echo --ort-from "$VENDOR") > "$WORK/logs/build_$V.log" 2>&1 || { echo "BUILD FAILED"; tail -5 "$WORK/logs/build_$V.log"; exit 2; }
rm -rf "$ZIP" && mkdir -p "$ZIP"
$LO "$PY" -m main.assist.package --out "$ZIP/gen3ai-addon-$V.zip" > "$WORK/logs/package_$V.log" 2>&1 || { echo "PACKAGING FAILED"; tail -5 "$WORK/logs/package_$V.log"; exit 2; }
(cd "$ZIP" && unzip -q "gen3ai-addon-$V.zip" && sha256sum "gen3ai-addon-$V.zip")
echo "commit $(git rev-parse HEAD)  version $V  zip $ZIP/gen3ai-addon-$V.zip"
export ASSIST_EXT=$ZIP/gen3ai-addon

# ---- the run's own servers (started here, stopped here, by PID)
STARTED=()
stop() { [ "${KEEP_SERVERS:-}" = 1 ] && { echo "servers left running: ${STARTED[*]:-none}"; return; }; for p in "${STARTED[@]:-}"; do [ -n "$p" ] && kill "$p" 2>/dev/null; done; }
trap stop EXIT
if listening "127.0.0.1:$SHOWDOWN_PORT" && listening "127.0.0.1:$SERVICE_PORT" && listening "127.0.0.3:$SERVICE_PORT"; then
	echo "using the servers already listening on $SHOWDOWN_PORT and $SERVICE_PORT"
elif listening ":$SHOWDOWN_PORT" || listening ":$SERVICE_PORT"; then
	echo "port $SHOWDOWN_PORT or $SERVICE_PORT is taken by something else"; exit 2
else
	[ -f deps/pokemon-showdown/config/config.js ] || { sed "s/^exports.bindaddress = .*/exports.bindaddress = '127.0.0.1';/" deps/pokemon-showdown/config/config-example.js > deps/pokemon-showdown/config/config.js; }
	grep -q "^exports.bindaddress = '127.0.0.1'" deps/pokemon-showdown/config/config.js || { echo "this checkout's Showdown config does not bind 127.0.0.1"; exit 2; }
	# (--preserve-symlinks: a worktree's server must read the worktree's own config, not the main checkout's)
	setsid $LO node --preserve-symlinks --preserve-symlinks-main deps/pokemon-showdown/pokemon-showdown start --no-security "$SHOWDOWN_PORT" > "$WORK/logs/showdown.log" 2>&1 &
	setsid $LO "$PY" -m main.assist --port "$SERVICE_PORT" > "$WORK/logs/service.log" 2>&1 &
	setsid nice -n 19 "$PY" "$HERE/fwd.py" 127.0.0.3 "$SERVICE_PORT" > "$WORK/logs/fwd.log" 2>&1 &
	for _ in $(seq 60); do listening "127.0.0.1:$SHOWDOWN_PORT" && listening "127.0.0.1:$SERVICE_PORT" && listening "127.0.0.3:$SERVICE_PORT" && break; sleep 1; done
	STARTED=("$(pid_on "127.0.0.1:$SHOWDOWN_PORT")" "$(pid_on "127.0.0.1:$SERVICE_PORT")" "$(pid_on "127.0.0.3:$SERVICE_PORT")")
	listening "127.0.0.1:$SHOWDOWN_PORT" && listening "127.0.0.3:$SERVICE_PORT" || { echo "the servers did not come up: see $WORK/logs"; exit 2; }
	echo "servers started: ${STARTED[*]}"
fi

# ---- the scenes
SH=$WORK/shots/$V
T=$(date +%H%M%S)
FX=$HERE/fixtures
COMMON="--port=$SHOWDOWN_PORT --url=http://127.0.0.3:$SERVICE_PORT --token=$GEN3AI_ASSIST_TOKEN_FILE --teams=$FX/teams.json"
FAILED=()
want() { [ "$ONLY" = all ] || [[ ",$ONLY," == *",$1,"* ]]; }
RAN=0
verdict() { RAN=$((RAN + 1)); echo "   exit $2"; [ "$2" = 0 ] || FAILED+=("$1"); }
scene() { name=$1; shift; want "$name" || return 0; mkdir -p "$SH/$name"; echo "== $name $(date +%T)"
	$LO node "$HERE/bench.mjs" $COMMON --shots="$SH/$name" --profile="$WORK/profiles/${V}_${name}_$T" --out="$WORK/logs/bench_${V}_$name.json" "$@" > "$WORK/logs/bench_${V}_$name.log" 2>&1; verdict "$name" $?; }
alone() { name=$1; want "$name" || return 0; mkdir -p "$SH/$name"; echo "== $name $(date +%T)"; $LO node "$HERE/$name.mjs" --shots="$SH/$name" > "$WORK/logs/${name}_$V.log" 2>&1; verdict "$name" $?; }
alone buttons
alone fit
scene trap --backend=box --scene=trap --trap="$FX/trap_teams.json"
scene views --backend=box --scene=views
scene play --backend=box --games=1 --reach=late
scene lose --backend=box --games=1 --pick=last --reach=replacement
scene p2 --backend=box --games=1 --seat=p2 --turns=25
scene sub --backend=box --games=1 --pair="$FX/pairs.json" --case=sub --turns=8 --need=its_Substitute
scene marked --backend=box --games=1 --pair="$FX/pairs.json" --case=marked --turns=40 --reach=nicknames
scene counter --backend=box --games=1 --pair="$FX/pairs.json" --case=counter --turns=6 --need=they_have_shown_Counter
scene browser --backend=browser --games=1 --reach=late
scene forfeit --backend=box --scene=forfeit
scene forfeit_newer --backend=box --scene=forfeit --client=newer
scene play_newer --backend=box --games=1 --client=newer --reach=late
scene home --backend=box --scene=home
scene home_newer --backend=box --scene=home --client=newer
scene lookback --backend=box --scene=lookback --pair="$FX/pairs.json" --case=frail
scene lookback_newer --backend=box --scene=lookback --pair="$FX/pairs.json" --case=frail --client=newer
for c in older newer; do
	name=finished$([ $c = newer ] && echo _newer); want "$name" || continue; mkdir -p "$SH/$name"; echo "== $name $(date +%T)"
	$LO node "$HERE/finished.mjs" $COMMON --client=$c --shots="$SH/$name" --profile="$WORK/profiles/${V}_${name}_$T" --out="$WORK/logs/bench_${V}_$name.json" > "$WORK/logs/bench_${V}_$name.log" 2>&1; verdict "$name" $?
done
scene notsaved --backend=box --scene=notsaved --others=off
scene notsaved_newer --backend=box --scene=notsaved --others=off --client=newer
scene split --backend=box --scene=split
scene split_newer --backend=box --scene=split --client=newer
scene marks --backend=box --scene=marks
scene marks_newer --backend=box --scene=marks --client=newer
# THE LADDER SET TABLE: a service of this scene's own, WITH the bench's flag, and its own forwarder; stopped by PID after
if want sets || want sets_newer; then
	if listening ":$SETS_PORT"; then echo "== sets: port $SETS_PORT is taken: not run"; FAILED+=("sets"); else
		setsid $LO "$PY" -m main.assist --port "$SETS_PORT" --set-table-for-test-servers > "$WORK/logs/service_sets.log" 2>&1 &
		setsid nice -n 19 "$PY" "$HERE/fwd.py" 127.0.0.3 "$SETS_PORT" > "$WORK/logs/fwd_sets.log" 2>&1 &
		for _ in $(seq 90); do listening "127.0.0.1:$SETS_PORT" && listening "127.0.0.3:$SETS_PORT" && break; sleep 1; done
		SETS_PIDS=("$(pid_on "127.0.0.1:$SETS_PORT")" "$(pid_on "127.0.0.3:$SETS_PORT")")
		STARTED+=("${SETS_PIDS[@]}")
		if grep -q "TEST FLAG ON" "$WORK/logs/service_sets.log" && listening "127.0.0.3:$SETS_PORT"; then
			SETS="--port=$SHOWDOWN_PORT --url=http://127.0.0.3:$SETS_PORT --token=$GEN3AI_ASSIST_TOKEN_FILE --teams=$FX/teams.json --backend=box --games=1 --turns=10 --need=counted_from_ladder_games --reach=sets"
			for c in older newer; do
				name=sets$([ $c = newer ] && echo _newer); want "$name" || continue; mkdir -p "$SH/$name"; echo "== $name $(date +%T)"
				$LO node "$HERE/bench.mjs" $SETS --client=$c --shots="$SH/$name" --profile="$WORK/profiles/${V}_${name}_$T" --out="$WORK/logs/bench_${V}_$name.json" > "$WORK/logs/bench_${V}_$name.log" 2>&1; verdict "$name" $?
			done
		else echo "== sets: the flagged service did not come up, or did not say its flag: see $WORK/logs/service_sets.log"; FAILED+=("sets"); fi
		for p in "${SETS_PIDS[@]}"; do [ -n "$p" ] && kill "$p" 2>/dev/null; done
		# (stopped even with KEEP_SERVERS=1: a service with the bench's flag is never left running; and not killed again at exit)
		KEPT=(); for p in "${STARTED[@]}"; do [[ " ${SETS_PIDS[*]} " == *" $p "* ]] || KEPT+=("$p"); done; STARTED=("${KEPT[@]}")
	fi
fi
if want proof; then
	mkdir -p "$SH/proof"; echo "== proof $(date +%T)"; rm -f "$WORK/logs/proof_$V.jsonl"
	$LO node "$HERE/proof.mjs" $COMMON --profile="$WORK/profiles/${V}_proof_$T" --shots="$SH/proof" --out="$WORK/logs/proof_$V.jsonl" --backend=box --only=reload,guess --frames="$WORK/logs/proof_frames_$V" > "$WORK/logs/proof_$V.log" 2>&1
	verdict proof $?
fi
# (a list of scenes none of which exists would otherwise end as "0 failed", with nothing run)
[ "$RAN" -gt 0 ] || { echo "== NOT REACHED: no scene of that name: $ONLY"; FAILED+=("no_scene"); }
# THE STANDING CHECK: nothing a bench played is in the owner's folder
if [ -n "$(owner_files)" ]; then echo "== owner folder NOT EMPTY: a bench game reached where real games go:"; owner_files; FAILED+=("owner_folder"); else echo "== owner folder empty ($GEN3AI_ASSIST_GAMES_DIR)"; fi
echo "== done $(date +%T): ${#FAILED[@]} failed ${FAILED[*]:-}"
[ ${#FAILED[@]} -eq 0 ]
