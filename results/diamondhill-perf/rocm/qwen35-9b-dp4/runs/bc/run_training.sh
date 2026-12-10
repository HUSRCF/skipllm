#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
trap 'status=$?; printf "%s\n" "$status" > overall-training' EXIT
test "$(cat overall-probe)" = 0
[[ -s tile.json ]] || exit 0
python3 instrument_pair.py
python_bin=/home/pc/anaconda3/envs/gemma4-cpu/bin/python
"$python_bin" check_order.py
export COMPACT_REPLAY_LOSS=0
common=(--max-steps 6 --benchmark-warmup 2 --retain-replay-vocab-rows 4096
  --router-mask-warmup 1 --fused-replay-vocab-gradient)
sha256sum *.py run_context.sh run_training.sh run_probe.sh tile.json > source.sha256
PAIR_REPLAY_VOCAB=1 bash run_context.sh 4096 4096 paired 9 "${common[@]}"
bash run_context.sh 4096 4096 reference 9 "${common[@]}"
