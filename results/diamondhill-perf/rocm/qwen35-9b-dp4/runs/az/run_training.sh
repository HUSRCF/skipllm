#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
trap 'status=$?; printf "%s\n" "$status" > overall-train' EXIT
test "$(cat overall-preflight)" = 0
python3 instrument_math.py
export COMPACT_REPLAY_LOSS=0
common=(--max-steps 6 --benchmark-warmup 2 --retain-replay-vocab-rows 4096
  --router-mask-warmup 1 --fused-replay-vocab-gradient)
sha256sum *.py run_context.sh run_preflight.sh run_training.sh > source.sha256
FUSED_MATH_VOCAB=1 bash run_context.sh 4096 4096 fused 9 "${common[@]}"
bash run_context.sh 4096 4096 reference 9 "${common[@]}"
