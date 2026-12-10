#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
trap 'status=$?; printf "%s\n" "$status" > overall-training' EXIT
python3 instrument_convolution.py
sha256sum *.py run_context.sh run_conv_training.sh > sources.sha256
common=(--retain-replay-vocab-rows 4096 --router-mask-warmup 1 --fused-replay-vocab-gradient
  --paired-replay-vocab-gradient --paired-replay-vocab-input-gradient --fused-9b-sft
  --max-steps 8 --benchmark-warmup 2)
FUSED_CONV_FORWARD=1 bash run_context.sh 4096 4096 fused-conv 9 "${common[@]}"
bash run_context.sh 4096 4096 reference 9 "${common[@]}"
