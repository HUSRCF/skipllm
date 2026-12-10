#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
trap 'status=$?; printf "%s\n" "$status" > overall-training' EXIT
test "$(cat overall-probe)" = 0
python3 instrument_forward.py
/home/pc/anaconda3/envs/gemma4-cpu/bin/python check_forward_order.py
sha256sum *.py run_context.sh run_training.sh > train-sources.sha256
common=(--max-steps 6 --benchmark-warmup 2 --retain-replay-vocab-rows 4096 --router-mask-warmup 1
  --fused-replay-vocab-gradient --paired-replay-vocab-gradient --paired-replay-vocab-input-gradient)
PAIRED_REPLAY_FORWARD=1 bash run_context.sh 4096 4096 forward-pair 9 "${common[@]}"
bash run_context.sh 4096 4096 reference 9 "${common[@]}"
