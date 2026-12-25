#!/usr/bin/env bash
# This read's Foul Play interpreter: jemalloc on huge pages, about 13 % more visits a CPU second (the 2026-12-24
# bench, PREREG §4). An allocator changes no search: the budget is visits. `setup_foulplay.sh` puts it in the venv.
exec env LD_PRELOAD=/usr/lib/x86_64-linux-gnu/libjemalloc.so.2 \
  MALLOC_CONF=thp:always,metadata_thp:always,dirty_decay_ms:60000 "$(dirname "$(readlink -f "$0")")/python" "$@"
