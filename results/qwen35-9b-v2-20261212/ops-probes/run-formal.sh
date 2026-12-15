#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "$0")"
run_dir=$PWD
shared=/media/PM4500/skipllm
probe=$shared/results/qwen35-9b-native-probe-20261206
py=/home/pc/anaconda3/envs/gemma4-cpu/bin/python
exec 9>formal-controller.lock
flock -n 9
sha256sum --strict --check --quiet INPUTS.SHA256
(cd code && sha256sum --strict --check --quiet SHA256SUMS)

read -r chunk pad checkpoint resident batch_tails < <("$py" -I - <<'PY'
import hashlib
import json
from pathlib import Path

gate = json.loads(Path("verified-gate.json").read_text())
if not gate["passed"]:
    raise SystemExit("The throughput and memory gate did not pass")
if hashlib.sha256(Path("code/SHA256SUMS").read_bytes()).hexdigest() != gate["formal_code_manifest_sha256"]:
    raise SystemExit("The verified gate is for a different training snapshot")
if hashlib.sha256(Path("schedule.json").read_bytes()).hexdigest() != gate["schedule_sha256"]:
    raise SystemExit("The verified gate is for a different training schedule")
print(*(gate["recipe"][key] for key in ("chunk", "math_pad", "layer_checkpoint", "optimizer_gib", "batch_tails")))
PY
)

export PYTHONPATH="$run_dir/code:$probe/code:$shared/qwen35-reader-pilot/deps/fla-0.6.0:$shared"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false PYTHONFAULTHANDLER=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
SKIPLLM_CODE_MANIFEST_SHA256=$(sha256sum code/SHA256SUMS)
export SKIPLLM_CODE_MANIFEST_SHA256="${SKIPLLM_CODE_MANIFEST_SHA256%% *}"
SKIPLLM_INPUT_MANIFEST_SHA256=$(sha256sum INPUTS.SHA256)
export SKIPLLM_INPUT_MANIFEST_SHA256="${SKIPLLM_INPUT_MANIFEST_SHA256%% *}"
source "$run_dir/checkpoint-io-retry/activate.sh"

main=(
  --model "$shared/models/Qwen3.5-9B" --data "$run_dir/data" --frozen-schedule "$run_dir/schedule.json"
  --context 4096 --batch-math 1 --math-micro-per-step 16 --batch-fineweb 1
  --math-weight 0.8 --math-token-cap 220 --bf16-zero --zero-allgather --retain-grad-buckets
  --fla-conv-backward --chunk "$chunk" --math-pad-to-multiple "$pad" --precompute-token-indices
  --precompute-batch-counts --eval-batch 1 --seed 3417 --fused-9b-sft --retain-math-vocab-projection
  --gemm-table "$probe/dp4-sft-gemm-20261206i/scan/tuned.csv" --split-replay-ranks
  --replay-micro-per-step 1 --layer-checkpoint-threshold "$checkpoint" --pipelined-adamw-gib "$resident"
  --eval-every 400 --resume-every 100 --log-every 10 --devices 0 1 2 3 4 5 6 7
)
four=(
  --mode dyn20_24_28_32 --inter-weight 0.50 --deep-weight 0.35 --short-weight 0.15
  --inter-kl-weight 0.20 --router-ema-momentum 0.99
)
if [[ "$batch_tails" == "True" ]]; then
  four+=(--batch-fixed-tails)
fi

run_worker() {
  local name=$1
  shift
  local out="$run_dir/$name"
  mkdir -p "$out"
  (
    flock -n 8
    if [[ -s "$out/done.json" && -s "$out/final.pt" ]]; then
      return 0
    fi
    exec >>"$out/train.log" 2>&1
    date -u +%FT%TZ
    "$py" -u code/qwen_native_skip_sft.py launch --rocm --out "$out" "${main[@]}" "$@"
  ) 8>"$out/launch.lock"
}

seam=(--epochs 1 --max-steps 600 --seam-only --seam-with-math --lr 5e-5 --lr-min 5e-6
      --warmup-steps 50 --archive-steps 600)
sft=(--epochs 2 --max-steps 3916 --lr 1.5e-5 --lr-min 1.5e-6 --warmup-steps 150
     --seam-lr-scale 2.3333333333333335 --archive-steps 3916)

run_worker dynamic-seam "${four[@]}" "${seam[@]}" --router-mask-warmup 100
"$py" -I - <<'PY'
import json
from pathlib import Path

ce = json.loads(Path("dynamic-seam/done.json").read_text())["final_subval"]["subval_short_ce"]
if not ce < .55:
    raise SystemExit(f"Stage-1 20L CE gate pending: {ce:.4f}")
PY
run_worker dynamic "${four[@]}" "${sft[@]}" --router-mask-warmup 100 \
  --router-anneal-start 200 --router-anneal-end 1800 --init-checkpoint "$run_dir/dynamic-seam/final.pt"
static=static24_l1_16_l25_32
run_worker static-seam --mode "$static" "${seam[@]}"
run_worker static24 --mode "$static" "${sft[@]}" --init-checkpoint "$run_dir/static-seam/final.pt"
run_worker native32 --mode native32 "${sft[@]}"
