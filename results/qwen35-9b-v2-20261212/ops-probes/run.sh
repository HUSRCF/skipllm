#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "$0")"
label=${1:?missing label}
chunk=${2:?missing vocabulary chunk}
first=${3:?missing first GPU}
code=${4:?missing code directory}
steps=${5:?missing step count}
shift 5
if [[ "$first" == all ]]; then
  devices=(0 1 2 3 4 5 6 7)
else
  devices=("$first" "$((first+1))" "$((first+2))" "$((first+3))")
fi
out="$PWD/$label"
mkdir -p "$out"
exec 9>"$out/launch.lock"
flock -n 9
if [[ -s "$out/benchmark.json" ]]; then
  exit 0
fi
exec >>"$out/train.log" 2>&1

shared=/media/PM4500/skipllm
probe=$shared/results/qwen35-9b-native-probe-20261206
py=/home/pc/anaconda3/envs/gemma4-cpu/bin/python
export PYTHONPATH="$PWD/$code:$probe/code:$shared/qwen35-reader-pilot/deps/fla-0.6.0:$shared"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false PYTHONFAULTHANDLER=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export SKIPLLM_CODE_MANIFEST_SHA256
SKIPLLM_CODE_MANIFEST_SHA256=$(sha256sum "$code/SHA256SUMS")
SKIPLLM_CODE_MANIFEST_SHA256=${SKIPLLM_CODE_MANIFEST_SHA256%% *}
run_dir=$(realpath ../registered)
source "$run_dir/checkpoint-io-retry/activate.sh"

"$py" -u "$code/qwen_native_skip_sft.py" launch --rocm --devices "${devices[@]}" \
  --model "$shared/models/Qwen3.5-9B" --data "$PWD/../data" --out "$out" \
  --frozen-schedule "$PWD/../registered/schedule.json" --mode dyn20_24_28_32 \
  --context 4096 --epochs 2 --batch-math 1 --math-micro-per-step 16 --batch-fineweb 1 \
  --math-weight 0.8 --math-token-cap 220 --bf16-zero --zero-allgather --retain-grad-buckets \
  --fla-conv-backward --chunk "$chunk" --precompute-token-indices --precompute-batch-counts \
  --eval-batch 1 --seed 3417 --fused-9b-sft \
  --gemm-table "$probe/dp4-sft-gemm-20261206i/scan/tuned.csv" \
  --inter-weight 0.50 --deep-weight 0.35 --short-weight 0.15 \
  --inter-kl-weight 0.20 --router-ema-momentum 0.99 \
  --max-steps "$steps" --benchmark-warmup 3 --log-every 1 \
  --replay-micro-per-step 1 --layer-checkpoint-threshold 512 \
  --pipelined-adamw-gib 3 --seam-lr-scale 2.3333333333333335 \
  --lr 1.5e-5 --lr-min 1.5e-6 --warmup-steps 4 \
  --router-mask-warmup 0 --router-anneal-start 0 --router-anneal-end 4 "$@"
