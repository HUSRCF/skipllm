#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
trap 'status=$?; printf "%s\n" "$status" > finished' EXIT
base=/media/PM4500/skipllm/results/qwen35-9b-native-probe-20261206
root=/media/PM4500/skipllm
python_bin=/home/pc/anaconda3/envs/gemma4-cpu/bin/python
export PYTHONPATH="$PWD:$base/code:$root/qwen35-reader-pilot/deps/fla-0.6.0:$root"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false PYTHONFAULTHANDLER=1
common=(launch --rocm --devices 0 1 2 3 --mode dyn20_32 --model "$root/models/Qwen3.5-9B"
  --epochs 1 --max-steps 4 --benchmark-warmup 1 --benchmark-eval --eval-batch 1
  --batch-math 1 --math-micro-per-step 16 --batch-fineweb 1 --replay-micro-per-step 2
  --bf16-zero --zero-allgather --retain-grad-buckets --fla-conv-backward
  --retain-math-vocab-projection --precompute-token-indices --precompute-batch-counts
  --layer-checkpoint-threshold 1024 --chunk 128 --reuse-oracle-kl --router-mask-warmup 0
  --inter-kl-weight 0.2 --lr 1.5e-5 --lr-min 1.5e-6 --warmup-steps 2 --seed 3417
  --eval-every 100 --log-every 1 --gemm-table "$base/dp4-sft-gemm-20261206i/scan/tuned.csv")

run_arm() {
  local context=$1 data=$2 name=$3 budget=$4
  shift 4
  local status=0
  printf '%s Starting %s\n' "$(date -u +%FT%TZ)" "$name"
  "$python_bin" -u qwen_native_skip_sft.py "${common[@]}" --context "$context" \
    --data "$PWD/data/$data" --out "$PWD/$name" --pipelined-adamw-gib "$budget" "$@" > "$name.log" 2>&1 || status=$?
  printf '%s\n' "$status" > "$name.exit"
  return "$status"
}

if [[ $# -gt 0 ]]; then
  run_arm "$@"
else
  "$python_bin" -u build_fixtures.py "$base/tokenized" "$PWD/data"
  for fixture in 2048 2048-stress 1024; do
    if [[ "$fixture" == 1024 ]]; then context=1024; else context=2048; fi
    if ! run_arm "$context" "$fixture" "$fixture-all" 9; then
      if [[ "$context" == 2048 ]] && grep -Eqi '(OutOfMemoryError|HIP out of memory|CUDA out of memory)' "$fixture-all.log"; then
        run_arm "$context" "$fixture" "$fixture-all-budget7" 7
      else
        exit 1
      fi
    fi
  done
fi
