#!/usr/bin/env bash
# Rebuild this read's Foul Play (PREREG §3) under $1: the Arena's fork, its patched engine, its own venv, its set data.
# A frozen record of the registration, never a tool. The set data are the files fetched on 2026-12-24 ($1/data).
set -euo pipefail
R=${1:?root dir}; HERE=$(cd "$(dirname "$0")" && pwd); cd "$R"
[ -d foul-play ] || git clone https://github.com/scheibo/foul-play.git foul-play
git -C foul-play checkout -q --detach 2006827f0f6ee71444a8ec232a54825fa6fd4d65
[ -d poke-engine ] || git clone https://github.com/pmariglia/poke-engine.git poke-engine
git -C poke-engine checkout -q --detach f7b147f13637ceecc1b0d1e9172ec232af4d45d0
[ -d venv ] || python3.13 -m venv venv
venv/bin/pip -q install maturin websockets==14.1 requests==2.33.0 python-dateutil==2.8.0
venv/bin/python foul-play/scripts/patch_poke_engine.py poke-engine
(cd poke-engine/poke-engine-py && CARGO_TARGET_DIR="$R/build/target" RUSTFLAGS="-C target-cpu=native -C strip=symbols" \
  CARGO_PROFILE_RELEASE_LTO=thin CARGO_PROFILE_RELEASE_CODEGEN_UNITS=1 ../../venv/bin/maturin build --release \
  --interpreter ../../venv/bin/python --no-default-features --features poke-engine/gen3 --out "$R/build/wheels")
venv/bin/pip -q install --force-reinstall --no-deps build/wheels/poke_engine-*.whl
c=foul-play/fp/data/pkmn_sets_cache/gen3ou; s=foul-play/fp/data/smogon_stats_cache; mkdir -p $c $s
cp data/showdown_sets.json data/pokemon_full_sets.json data/replay_moves.json $c/; cp data/gen3ou-0.json $s/
cp "$HERE/arena_ws_run.py" foul-play/run.py; cp "$HERE/fp_python.sh" venv/bin/fp_python.sh
git -C foul-play -c user.name=r1 -c user.email=r1@localhost commit -qam "run.py: the Arena agent on a websocket (gen3ai R1)" || true
git -C foul-play rev-parse HEAD
