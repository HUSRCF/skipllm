#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
trap 'status=$?; printf "%s\n" "$status" > overall-training' EXIT
test "$(cat overall-confirm)" = 0
test -s exact-bmm
/home/pc/anaconda3/envs/gemma4-cpu/bin/python check_grouped.py
python3 instrument_grouped.py
sha256sum *.py run_context.sh run_training.sh > train-sources.sha256
common=(--max-steps 6 --benchmark-warmup 2 --retain-replay-vocab-rows 4096 --router-mask-warmup 1
  --fused-replay-vocab-gradient --paired-replay-vocab-gradient)
GROUP_REPLAY_DX=1 bash run_context.sh 4096 4096 grouped 9 "${common[@]}"
bash run_context.sh 4096 4096 paired 9 "${common[@]}"
