#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
trap 'status=$?; printf "%s\n" "$status" > overall-recovery' EXIT
python3 instrument_recovery.py
sha256sum *.py run_recovery_pair.sh > measured-source.sha256
root=/media/PM4500/skipllm
base=$root/results/qwen35-9b-native-probe-20261206
python_bin=/home/pc/anaconda3/envs/gemma4-cpu/bin/python
export PYTHONPATH="$PWD:$base/code:$root/qwen35-reader-pilot/deps/fla-0.6.0:$root"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false PYTHONFAULTHANDLER=1
common=(launch --rocm --devices 0 1 2 3 --mode dyn20_32 --model "$root/models/Qwen3.5-9B"
  --data "$PWD/data/4096" --context 4096 --epochs 1 --batch-math 1 --math-micro-per-step 16
  --batch-fineweb 1 --replay-micro-per-step 2 --max-steps 5 --bf16-zero --zero-allgather
  --pipelined-adamw-gib 9 --retain-grad-buckets --fla-conv-backward --retain-math-vocab-projection
  --precompute-token-indices --precompute-batch-counts --layer-checkpoint-threshold 1024 --chunk 128
  --retain-replay-vocab-rows 4096 --fused-replay-vocab-gradient --paired-replay-vocab-gradient
  --paired-replay-vocab-input-gradient --fused-9b-sft --reuse-oracle-kl --router-mask-warmup 1
  --inter-kl-weight 0.2 --lr 1.5e-5 --lr-min 1.5e-6 --warmup-steps 2 --seed 3417
  --eval-batch 1 --eval-every 100 --log-every 1 --archive-steps --resume-every 3
  --gemm-table "$base/dp4-sft-gemm-20261206i/scan/tuned.csv" --out "$PWD/overlap")
date -u
CHECKPOINT_REPLAY_SERIAL=1 "$python_bin" -u qwen_native_skip_sft.py "${common[@]}" > uninterrupted.log 2>&1
mkdir uninterrupted
cp overlap/{design.json,curve.jsonl,subval-step-0.json,subval-step-5.json,done.json,end-state-rank-*.json} uninterrupted/
date -u
"$python_bin" -u qwen_native_skip_sft.py "${common[@]}" > resumed.log 2>&1
