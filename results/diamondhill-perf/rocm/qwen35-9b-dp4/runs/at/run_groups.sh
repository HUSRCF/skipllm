#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
trap 'status=$?; printf "%s\n" "$status" > overall-ckpt-group' EXIT
python3 instrument_grouped_checkpoint.py

run_arm() {
  CHECKPOINT_GROUP_SIZE=$1 COMPACT_REPLAY_LOSS=1 bash run_context.sh 4096 4096 "$2" 9 \
    --max-steps 6 --benchmark-warmup 2 --retain-replay-vocab-rows 4096
}

if ! run_arm 2 group-2; then
  grep -Eqi '(OutOfMemoryError|HIP out of memory|CUDA out of memory)' group-2.log
fi
run_arm 1 reference
