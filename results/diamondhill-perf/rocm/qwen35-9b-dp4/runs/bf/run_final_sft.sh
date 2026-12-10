#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
trap 'status=$?; printf "%s\n" "$status" > overall-final-sft' EXIT
test "$(cat overall-kernels)" = 0
sha256sum qwen_native_skip_sft.py qwen_replay_vocab.py > production.sha256
python3 instrument_benchmark.py
sha256sum *.py run_final_sft.sh run_context.sh > measured-source.sha256
bash run_context.sh 4096 4096 final 9 --max-steps 6 --benchmark-warmup 2 \
  --retain-replay-vocab-rows 4096 --router-mask-warmup 1 --fused-replay-vocab-gradient \
  --paired-replay-vocab-gradient
