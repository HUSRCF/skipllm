#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
trap 'status=$?; printf "%s\n" "$status" > overall-lifetime' EXIT
root=/media/PM4500/skipllm
base=$root/results/qwen35-9b-native-probe-20261206
prior=/media/P4501/skipllm-runs/qwen35-9b-vocab-stream-20261207bg
while [[ ! -f "$prior/overall-training" ]]; do
    [[ -e "/proc/$(cat "$prior/training.pid")" ]] || exit 1
    sleep 8
done
test "$(cat "$prior/overall-training")" = 0
export PYTHONPATH="$PWD:$base/code:$root/diamondhill-perf/code:$root"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONFAULTHANDLER=1
/home/pc/anaconda3/envs/gemma4-cpu/bin/python -u probe_overlap.py
sha256sum *.py run_context.sh run_lifetime.sh > sources.sha256
REPLAY_WEIGHT_DEPTH=1 bash run_context.sh 4096 4096 lifetime 9 --max-steps 6 --benchmark-warmup 2 \
  --retain-replay-vocab-rows 4096 --router-mask-warmup 1 --fused-replay-vocab-gradient --paired-replay-vocab-gradient
