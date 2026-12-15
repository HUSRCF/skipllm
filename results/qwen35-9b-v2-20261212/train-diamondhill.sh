#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "$0")"
run_dir=$PWD
shared=/media/PM4500/skipllm
model=$shared/models/Qwen3.5-9B
probe=$shared/results/qwen35-9b-native-probe-20261206
py=/home/pc/anaconda3/envs/gemma4-cpu/bin/python
export PYTHONPATH="$run_dir/code:$probe/code:$shared/qwen35-reader-pilot/deps/fla-0.6.0:$shared"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false PYTHONFAULTHANDLER=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
SKIPLLM_CODE_MANIFEST_SHA256=$(sha256sum code/SHA256SUMS)
export SKIPLLM_CODE_MANIFEST_SHA256="${SKIPLLM_CODE_MANIFEST_SHA256%% *}"
(cd code && sha256sum --check --strict --quiet SHA256SUMS)
source "$run_dir/checkpoint-io-retry/activate.sh"

main=(
  --model "$model" --context 4096 --batch-math 1 --math-micro-per-step 16 --batch-fineweb 1
  --math-weight 0.8 --math-token-cap 220 --bf16-zero --zero-allgather --retain-grad-buckets
  --fla-conv-backward --chunk 128 --precompute-token-indices --precompute-batch-counts
  --eval-batch 1 --seed 3417 --fused-9b-sft
  --gemm-table "$probe/dp4-sft-gemm-20261206i/scan/tuned.csv"
)
four=(
  --mode dyn20_24_28_32 --inter-weight 0.50 --deep-weight 0.35 --short-weight 0.15
  --inter-kl-weight 0.20 --router-ema-momentum 0.99
)
step_path=code/qwen_native_skip_sft.py

run_worker() {
  local out=$1
  shift
  mkdir -p "$out"
  (
    flock -n 9
    if [[ -s "$out/done.json" && -s "$out/final.pt" ]] || [[ -s "$out/benchmark.json" ]]; then
      return 0
    fi
    exec >>"$out/train.log" 2>&1
    date -u +%FT%TZ
    "$py" -u "$step_path" launch --rocm --out "$out" "${main[@]}" "$@"
  ) 9>"$out/launch.lock"
}

arm=${1:?expected smoke, dynamic, or controls}
case "$arm" in smoke|dynamic|controls) ;; *) exit 2 ;; esac
sha256sum --check --quiet final-inputs.SHA256
data="$run_dir/data"
schedule="$run_dir/schedule.json"
devices=(0 1 2 3)
if [[ "$arm" == controls ]]; then
  devices=(4 5 6 7)
fi
threshold=${2:-512}
if [[ "$arm" == smoke ]]; then
  run_worker "$run_dir/smoke-ckpt-$threshold" --devices "${devices[@]}" --data "$data" --frozen-schedule "$schedule" \
    "${four[@]}" --epochs 2 --max-steps 20 --benchmark-warmup 3 --log-every 1 \
    --replay-micro-per-step 1 --layer-checkpoint-threshold "$threshold" \
    --pipelined-adamw-gib 3 --seam-lr-scale 2.3333333333333335 \
    --lr 1.5e-5 --lr-min 1.5e-6 --warmup-steps 4 \
    --router-mask-warmup 0 --router-anneal-start 0 --router-anneal-end 4
  exit
fi
"$py" - "$run_dir/smoke-ckpt-$threshold/benchmark.json" <<'PY'
import json
import sys

d = json.load(open(sys.argv[1]))
step = d["seconds"]/d["timed_steps"]
if not (step <= 17.0 and d["max_reserved_gib"] < 59):
    raise SystemExit(f"Smoke gate pending: {step:.2f} s/update, {d['max_reserved_gib']:.2f} GiB")
PY
common=(
  --devices "${devices[@]}" --data "$data" --replay-micro-per-step 1 --layer-checkpoint-threshold "$threshold"
  --pipelined-adamw-gib 3 --eval-every 400 --resume-every 100 --log-every 10 --frozen-schedule "$schedule"
)
sft=(
  --epochs 2 --max-steps 3916 --lr 1.5e-5 --lr-min 1.5e-6 --warmup-steps 150
  --seam-lr-scale 2.3333333333333335 --archive-steps 3916
)
seam=(
  --epochs 1 --max-steps 600 --seam-only --seam-with-math --lr 5e-5 --lr-min 5e-6
  --warmup-steps 50 --archive-steps 600
)
if [[ "$arm" == dynamic ]]; then
  run_worker "$run_dir/dynamic-seam" "${common[@]}" "${four[@]}" "${seam[@]}" --router-mask-warmup 100
  "$py" - "$run_dir/dynamic-seam/done.json" <<'PY'
import json
import sys

ce = json.load(open(sys.argv[1]))["final_subval"]["subval_short_ce"]
if not ce < .55:
    raise SystemExit(f"Stage-1 20L CE gate pending: {ce:.4f}")
PY
  run_worker "$run_dir/dynamic" "${common[@]}" "${four[@]}" "${sft[@]}" --router-mask-warmup 100 \
    --router-anneal-start 200 --router-anneal-end 1800 --init-checkpoint "$run_dir/dynamic-seam/final.pt"
else
  mode=static24_l1_16_l25_32
  run_worker "$run_dir/static-seam" "${common[@]}" --mode "$mode" "${seam[@]}"
  run_worker "$run_dir/static24" "${common[@]}" --mode "$mode" "${sft[@]}" \
    --init-checkpoint "$run_dir/static-seam/final.pt"
  run_worker "$run_dir/native32" "${common[@]}" --mode native32 "${sft[@]}"
fi
