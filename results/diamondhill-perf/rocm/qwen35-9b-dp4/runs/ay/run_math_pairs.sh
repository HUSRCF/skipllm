#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
trap 'status=$?; printf "%s\n" "$status" > overall-math-pairs' EXIT
root=/media/PM4500/skipllm
base=$root/results/qwen35-9b-native-probe-20261206
export PYTHONPATH="$PWD:$base/code:$root/qwen35-reader-pilot/deps/fla-0.6.0:$root"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONFAULTHANDLER=1
python_bin=/home/pc/anaconda3/envs/gemma4-cpu/bin/python
"$python_bin" -u audit_pair_schedule.py
if ! "$python_bin" -c 'import json; assert json.load(open("schedule.json"))["timed_pairs"] > 0'; then
  exit 0
fi
export COMPACT_REPLAY_LOSS=0
common=(--max-steps 6 --benchmark-warmup 2 --retain-replay-vocab-rows 4096
  --router-mask-warmup 1 --fused-replay-vocab-gradient)
if ! bash run_context.sh 4096 4096 paired-writer 9 "${common[@]}" --pair-equal-writer; then
  grep -Eqi '(OutOfMemoryError|HIP out of memory|CUDA out of memory)' paired-writer.log
fi
bash run_context.sh 4096 4096 reference 9 "${common[@]}"
