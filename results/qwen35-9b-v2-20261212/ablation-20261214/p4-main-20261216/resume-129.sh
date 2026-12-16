#!/bin/bash
set -euo pipefail
umask 077
ulimit -c 0
cd "$(dirname "$0")"
if [[ $# == 0 ]]; then exec numactl --cpunodebind=1 --membind=1 bash resume-129.sh bound; fi
[[ "$1" == bound && $# == 1 ]]
exec 8>p4.lock
flock -n 8
run_dir=$PWD
impl=$PWD/code
branch=$(realpath ../branch-l13-20-20261215)
shared=/media/PM4500/skipllm
probe=$shared/results/qwen35-9b-native-probe-20261206
py=/home/pc/anaconda3/envs/gemma4-cpu/bin/python
export PYTHONPATH="$impl:$probe/code:$shared/qwen35-reader-pilot/deps/fla-0.6.0:$shared"
export HF_HUB_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false PYTHONFAULTHANDLER=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
unset ROCR_VISIBLE_DEVICES HIP_VISIBLE_DEVICES CUDA_VISIBLE_DEVICES SKIPLLM_INIT_CHECKPOINT_SHA256
date -Is
numactl --show | grep -E 'policy:|cpubind:|membind:'
sha256sum --strict --quiet -c ACCEPT129.SHA256
sha256sum --strict --quiet -c RUN.SHA256
for dir in code checkpoint-io-retry hwpoison129; do (cd "$dir";sha256sum --quiet --strict -c SHA256SUMS);done
python3 -I -B -S hwpoison129/check-host-129.py
sha256sum --strict --quiet -c PATCH.SHA256
sha256sum --strict --quiet -c TRAIN.SHA256
python3 -I -B -S sanity.py
(cd "$shared/models/Qwen3.5-9B"; sha256sum --strict --quiet -c "$run_dir/MODEL.SHA256")
echo '09880223e2f8899063fe8ed71ec43c4982ab62d3dae71a8a2cfe157878b78e89  /media/PM4500/skipllm/results/qwen35-9b-native-probe-20261206/dp4-sft-gemm-20261206i/scan/tuned.csv' | sha256sum --quiet --strict -c -
(cd "$branch"; sha256sum --strict --quiet -c "$run_dir/SEAM.SHA256")
echo "$(date -Is) preflight passed: data, schedule, optimizer, model, GEMM, L13-20 seam and driver"
export SKIPLLM_CODE_MANIFEST_SHA256=$(sha256sum "$impl"/SHA256SUMS | cut -d' ' -f1)
export SKIPLLM_INPUT_MANIFEST_SHA256=$(sha256sum RUN.SHA256 | cut -d' ' -f1)
export SKIPLLM_INIT_CHECKPOINT_SHA256=$(head -1 SEAM.SHA256 | cut -d' ' -f1)
source "$run_dir/checkpoint-io-retry/activate.sh"
python3 -I -B -S hwpoison129/check-host-129.py
if [[ -s complete.json ]]; then echo "completed"; exit 0; fi
mkdir -p train
args=(--model "$shared/models/Qwen3.5-9B" --data "$run_dir/data" --frozen-schedule "$run_dir/schedule.json"
 --context 4096 --batch-math 1 --math-micro-per-step 16 --batch-fineweb 1
 --math-weight 0.8 --math-token-cap 220 --bf16-zero --zero-allgather --retain-grad-buckets
 --fla-conv-backward --chunk 512 --math-pad-to-multiple 16 --precompute-token-indices
 --precompute-batch-counts --eval-batch 1 --seed 3417 --fused-9b-sft --retain-math-vocab-projection
 --gemm-table "$probe/dp4-sft-gemm-20261206i/scan/tuned.csv" --split-replay-ranks
 --replay-micro-per-step 1 --layer-checkpoint-threshold 512 --pipelined-adamw-gib 7.625
 --eval-every 400 --devices 0 1 2 3 4 5 6 7
 --mode dyn20_24_28_32 --inter-weight 0.50 --deep-weight 0.35 --short-weight 0.15
 --inter-kl-weight 0.20 --router-ema-momentum 0.99 --batch-fixed-tails --seam-lr-scale 1)
args+=(--epochs 2 --max-steps 4070 --lr 1.5e-5 --lr-min 1.5e-6 --warmup-steps 150
      --router-mask-warmup 100 --router-anneal-start 200 --router-anneal-end 1800
      --init-checkpoint "$branch/seam-l13_20/final.pt" --archive-steps 2035 4070 --resume-every 200 --log-every 10)
if [[ ! -s train/done.json ]]; then
   echo "$(date -Is) Starting P4 full run"
   "$py" -B -u "$impl"/qwen_native_skip_sft.py launch --rocm --out "$run_dir/train" "${args[@]}" >>train/train.log 2>&1
fi
python3 -I -S -B hwpoison129/check-host-129.py
python3 -I -S -B finish.py
date -Is
