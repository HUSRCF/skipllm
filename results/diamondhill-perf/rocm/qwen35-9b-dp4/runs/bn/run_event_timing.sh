#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
trap 'status=$?; printf "%s\n" "$status" > overall-events' EXIT
python3 instrument_event_timing.py
bash run_context.sh 4096 4096 events 9 --max-steps 3 --benchmark-warmup 1 \
  --retain-replay-vocab-rows 4096 --router-mask-warmup 1 --fused-replay-vocab-gradient \
  --paired-replay-vocab-gradient --paired-replay-vocab-input-gradient --fused-9b-sft
