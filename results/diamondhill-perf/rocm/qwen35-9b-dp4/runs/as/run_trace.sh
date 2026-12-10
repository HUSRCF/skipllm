#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
trap 'status=$?; printf "%s\n" "$status" > overall-trace' EXIT
python3 instrument_replay_trace.py
COMPACT_REPLAY_LOSS=1 TRACE_REPLAY_GEMMS=1 bash run_context.sh 4096 4096 replay-trace 9 \
  --max-steps 3 --benchmark-warmup 2 --retain-replay-vocab-rows 4096
