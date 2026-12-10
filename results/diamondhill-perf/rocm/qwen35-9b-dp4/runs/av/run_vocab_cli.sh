#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
trap 'status=$?; printf "%s\n" "$status" > overall-vocab-cli' EXIT
python3 instrument_vocab_cli.py
export COMPACT_REPLAY_LOSS=0
common=(--max-steps 6 --benchmark-warmup 2 --retain-replay-vocab-rows 4096 --router-mask-warmup 1)
bash run_context.sh 4096 4096 fused-cli 9 "${common[@]}" --fused-replay-vocab-gradient
bash run_context.sh 4096 4096 reference 9 "${common[@]}"
