#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
trap 'status=$?; printf "%s\n" "$status" > overall-full-cache' EXIT
python3 instrument_replay_memory.py

run_cache() {
  local name=$1 rows=$2
  bash run_context.sh 4096 4096 "$name" 9 --max-steps 6 --benchmark-warmup 2 \
    --retain-replay-vocab-rows "$rows"
}

run_cache half-before 2048
if ! run_cache full 4096; then
  grep -Eqi '(OutOfMemoryError|HIP out of memory|CUDA out of memory)' full.log
  run_cache three-quarters 3072
fi
run_cache half-after 2048
