#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
trap 'status=$?; printf "%s\n" "$status" > overall-production' EXIT
sha256sum qwen_native_skip_sft.py qwen_replay_vocab.py > production.sha256
python3 instrument_benchmark.py
python_bin=/home/pc/anaconda3/envs/gemma4-cpu/bin/python
"$python_bin" check_order.py
root=/media/PM4500/skipllm
base=$root/results/qwen35-9b-native-probe-20261206
export PYTHONPATH="$PWD:$base/code:$root/qwen35-reader-pilot/deps/fla-0.6.0:$root"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONFAULTHANDLER=1
if "$python_bin" qwen_native_skip_sft.py launch --mode dyn20_32 --devices 0 1 2 3 --rocm \
    --paired-replay-vocab-input-gradient --out "$PWD/invalid" > invalid.log 2>&1; then
    exit 1
fi
rg -Fq -- '--paired-replay-vocab-input-gradient requires --paired-replay-vocab-gradient' invalid.log
sha256sum *.py run_production.sh run_context.sh > measured-source.sha256
common=(--max-steps 10 --benchmark-warmup 2 --retain-replay-vocab-rows 4096 --router-mask-warmup 1
  --fused-replay-vocab-gradient --paired-replay-vocab-gradient)
bash run_context.sh 4096 4096 reference 9 "${common[@]}"
bash run_context.sh 4096 4096 input-pair 9 "${common[@]}" --paired-replay-vocab-input-gradient
