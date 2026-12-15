#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "$0")"
run_dir=$PWD
root=/media/PM4500/skipllm
probe=$root/results/qwen35-9b-native-probe-20261206
py=/home/pc/anaconda3/envs/gemma4-cpu/bin/python
exec >>queue.log 2>&1
export PYTHONPATH="$run_dir/code:$probe/code:$root/qwen35-reader-pilot/deps/fla-0.6.0:$root"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false PYTHONFAULTHANDLER=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export SKIPLLM_CODE_MANIFEST_SHA256
SKIPLLM_CODE_MANIFEST_SHA256=$(sha256sum code/SHA256SUMS | cut -d ' ' -f 1)
(cd code && sha256sum --check --strict --quiet SHA256SUMS)
source "$run_dir/checkpoint-io-retry/activate.sh"
exec "$py" -u run-multiskip-9b.py
