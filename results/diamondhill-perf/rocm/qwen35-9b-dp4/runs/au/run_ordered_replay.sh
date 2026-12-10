#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
trap 'status=$?; printf "%s\n" "$status" > overall-ordered-replay' EXIT
python3 instrument_ordered_replay.py

run_arm() {
  FUSED_ORDERED_VOCAB=$1 COMPACT_REPLAY_LOSS=1 bash run_context.sh 4096 4096 "$2" 9 \
    --max-steps 6 --benchmark-warmup 2 --retain-replay-vocab-rows 4096
}

run_arm 1 fused-ordered
run_arm 0 reference
