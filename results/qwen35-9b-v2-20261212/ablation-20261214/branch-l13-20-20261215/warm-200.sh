#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
run_dir=$PWD
impl=$PWD/io/verified-code/seam
[[ "$1" == warm-a || "$1" == warm-b ]]
base=$(realpath ../../registered-optimized)
shared=/media/PM4500/skipllm
probe=$shared/results/qwen35-9b-native-probe-20261206
py=/home/pc/anaconda3/envs/gemma4-cpu/bin/python
export PYTHONPATH="$impl:$probe/code:$shared/qwen35-reader-pilot/deps/fla-0.6.0:$shared"
export HF_HUB_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false PYTHONFAULTHANDLER=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
unset ROCR_VISIBLE_DEVICES HIP_VISIBLE_DEVICES CUDA_VISIBLE_DEVICES SKIPLLM_INIT_CHECKPOINT_SHA256
sha256sum -c --strict --quiet RUN.SHA256
sha256sum -c --strict --quiet FORMAL.SHA256
(cd "$impl" && sha256sum --strict --quiet -c SHA256SUMS)
export SKIPLLM_CODE_MANIFEST_SHA256=$(sha256sum "$impl"/SHA256SUMS | cut -d' ' -f1)
export SKIPLLM_INPUT_MANIFEST_SHA256=$(sha256sum FORMAL.SHA256 | cut -d' ' -f1)
source "$run_dir/checkpoint-io-retry/activate.sh"
python3 -I -S -B check-host.py
args=(--model "$shared/models/Qwen3.5-9B" --data "$base/data" --frozen-schedule "$run_dir/schedule.json"
 --context 4096 --batch-math 1 --math-micro-per-step 16 --batch-fineweb 1
 --math-weight 0.8 --math-token-cap 220 --bf16-zero --zero-allgather --retain-grad-buckets
 --fla-conv-backward --chunk 512 --math-pad-to-multiple 16 --precompute-token-indices
 --precompute-batch-counts --eval-batch 1 --seed 3417 --fused-9b-sft --retain-math-vocab-projection
 --gemm-table "$probe/dp4-sft-gemm-20261206i/scan/tuned.csv" --split-replay-ranks
 --replay-micro-per-step 1 --layer-checkpoint-threshold 512 --pipelined-adamw-gib 3
 --eval-every 400 --devices 0 1 2 3 4 5 6 7
 --mode dyn20_24_28_32 --inter-weight 0.50 --deep-weight 0.35 --short-weight 0.15
 --inter-kl-weight 0.20 --router-ema-momentum 0.99 --batch-fixed-tails --seam-lr-scale 1)
case "$1" in
  smoke-a|smoke-b)
    name=smoke
    args+=(--epochs 1 --max-steps 2 --seam-only --seam-with-math --lr 5e-5 --lr-min 5e-6
           --warmup-steps 1 --router-mask-warmup 0 --archive-steps 2 --branch-after-step 1 --resume-every 1 --log-every 1)
    if [[ $1 == smoke-a ]];then args+=(--stop-after-step 1); fi ;;
  warm-a|warm-b)
    name=seam-l13_20
    args+=(--epochs 1 --max-steps 600 --seam-only --seam-with-math --lr 5e-5 --lr-min 5e-6
           --warmup-steps 50 --router-mask-warmup 100 --archive-steps 600 --branch-after-step 400 --resume-every 200 --log-every 10)
    if [[ $1 == warm-a ]];then args+=(--stop-after-step 400); fi ;;
  align)
    name=align-800
    sha256sum -c --quiet --strict SEAM.SHA256
    export SKIPLLM_INIT_CHECKPOINT_SHA256=$(head -1 SEAM.SHA256 | cut -d' ' -f1)
    args+=(--epochs 2 --max-steps 3916 --stop-after-step 800 --lr 1.5e-5 --lr-min 1.5e-6 --warmup-steps 150
           --router-mask-warmup 100 --router-anneal-start 200 --router-anneal-end 1800
           --init-checkpoint "$run_dir/seam-l13_20/final.pt" --archive-steps 800 --resume-every 200 --log-every 10) ;;
  *) exit 22;;
esac
mkdir -p "$name"
exec 8>"$name/launch.lock"
flock -n 8
echo "$(date -Is) $1"
exec >> "$name/train.log" 2>&1
echo "$(date -Is) $1"
exec numactl --cpunodebind=1 --preferred=1 "$py" -B -u "$impl"/qwen_native_skip_sft.py launch --rocm --out "$run_dir/$name" "${args[@]}"
