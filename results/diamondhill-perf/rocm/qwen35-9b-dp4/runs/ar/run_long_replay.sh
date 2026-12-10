#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
trap 'status=$?; printf "%s\n" "$status" > overall-long-replay' EXIT
python3 instrument_long_replay.py

run_arm() {
  COMPACT_REPLAY_LOSS=$1 bash run_context.sh 4096 4096 "$2" 9 \
    --max-steps 6 --benchmark-warmup 2 --retain-replay-vocab-rows 4096
}

run_arm 0 stock-before
if ! run_arm 1 compact-replay; then
  if ! grep -Eqi '(OutOfMemoryError|HIP out of memory|CUDA out of memory)' compact-replay.log; then
    exit 1
  fi
fi
run_arm 0 stock-after
