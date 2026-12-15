#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "$0")"
dest=$PWD
arm=${1:?arm}
kind=${2:?phase}
layout=${3:-dp4}
run_dir=$(realpath ../registered-optimized)
py=/home/pc/anaconda3/envs/gemma4-cpu/bin/python
shared=/media/PM4500/skipllm
probe=$shared/results/qwen35-9b-native-probe-20261206
sha256sum -c --quiet --strict RUN.SHA256
case "$arm" in
  tail1) schedule=$run_dir/schedule.json; scale=1.0; cards=(0 1 2 3);;
  short) schedule=$dest/candidate-shortest-only.json; scale=2.3333333333333335; cards=(4 5 6 7);;
  *) exit 22;;
esac
split=()
case "$layout" in
  dp4) resident=1;;
  dp8) resident=3; cards=(0 1 2 3 4 5 6 7);split=(--split-replay-ranks);;
  *) exit 22;;
esac
out="$dest/$kind-$layout-$arm"
case "$kind" in
  longest) stage=(--epochs 2 --max-steps 5 --benchmark-warmup 1 --benchmark-start-offset 1159 --warmup-steps 2
    --router-mask-warmup 0 --router-anneal-start 0 --router-anneal-end 2 --log-every 1);;
  train) stage=(--epochs 2 --max-steps 3916 --warmup-steps 150 --router-mask-warmup 100
    --router-anneal-start 200 --router-anneal-end 1800 --eval-every 400 --resume-every 100
    --log-every 10 --archive-steps 1958 3916);;
  *) exit 22;;
esac
mkdir -p "$out"
exec 8>"$out/controller.lock"
flock -n 8
if [[ -s "$out/done.json" && -s "$out/final.pt" ]] || [[ "$kind" == longest && -s "$out/benchmark.json" ]];then exit 0;fi
exec >> "$out/train.log" 2>&1
date -Is
export PYTHONPATH="$run_dir/code:$probe/code:$shared/qwen35-reader-pilot/deps/fla-0.6.0:$shared"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false PYTHONFAULTHANDLER=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export SKIPLLM_CODE_MANIFEST_SHA256=$(sha256sum "$run_dir/code/SHA256SUMS"|cut -d' ' -f1)
export SKIPLLM_INPUT_MANIFEST_SHA256=$(sha256sum RUN.SHA256|cut -d' ' -f1)
export SKIPLLM_INIT_CHECKPOINT_SHA256=$(head -1 sealed-inputs.SHA256|cut -d' ' -f1)
cd "$run_dir"
sha256sum --strict --check --quiet INPUTS.SHA256
(cd code && sha256sum --strict --check --quiet SHA256SUMS)
source "$run_dir/checkpoint-io-retry/activate.sh"
"$py" -u code/qwen_native_skip_sft.py launch --rocm --out "$out" \
  --model "$shared/models/Qwen3.5-9B" --data "$run_dir/data" --frozen-schedule "$schedule" \
  --context 4096 --batch-math 1 --math-micro-per-step 16 --batch-fineweb 1 \
  --math-weight 0.8 --math-token-cap 220 --bf16-zero --zero-allgather --retain-grad-buckets \
  --fla-conv-backward --chunk 512 --math-pad-to-multiple 16 --precompute-token-indices \
  --precompute-batch-counts --eval-batch 1 --seed 3417 --fused-9b-sft --retain-math-vocab-projection \
  --gemm-table "$probe/dp4-sft-gemm-20261206i/scan/tuned.csv" "${split[@]}" \
  --replay-micro-per-step 1 --layer-checkpoint-threshold 512 --pipelined-adamw-gib "$resident" \
  --devices "${cards[@]}" --mode dyn20_24_28_32 --inter-weight 0.50 --deep-weight 0.35 --short-weight 0.15 \
  --inter-kl-weight 0.20 --router-ema-momentum 0.99 --batch-fixed-tails \
  --init-checkpoint "$run_dir/dynamic-seam/final.pt" --seam-lr-scale "$scale" \
  --lr 1.5e-5 --lr-min 1.5e-6 "${stage[@]}"
date -Is
