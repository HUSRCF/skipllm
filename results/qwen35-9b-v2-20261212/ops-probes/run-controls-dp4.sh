#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "$0")"
run_dir=$PWD
shared=/media/PM4500/skipllm
probe=$shared/results/qwen35-9b-native-probe-20261206
py=/home/pc/anaconda3/envs/gemma4-cpu/bin/python

sha256sum --strict --check --quiet CONTROLS-DP4.SHA256
sha256sum --strict --check --quiet INPUTS.SHA256
(cd code && sha256sum --strict --check --quiet SHA256SUMS)

read -r chunk pad checkpoint resident < <("$py" -I - <<'PY'
import json
from pathlib import Path

recipe = json.loads(Path("verified-gate.json").read_text())["recipe"]
print(*(recipe[key] for key in ("chunk", "math_pad", "layer_checkpoint", "optimizer_gib")))
PY
)

# Hold the pending static launch while the active controller finishes the dynamic arm.
mkdir -p static-seam
exec 6<>static-seam/launch.lock
flock -n 6
printf '%s Queued Static24 on HIP 0–3 and Native32 on HIP 4–7 after Dynamic.\n' "$(date -Is)"
until [[ -s dynamic/done.json && -s dynamic/final.pt ]]; do
  sleep 20
done
"$py" -I - <<'PY'
import json
from pathlib import Path

result = json.loads(Path("dynamic/done.json").read_text())
if result["mode"] != "dyn20_24_28_32" or result["total_steps"] != 3916:
    raise SystemExit("Unexpected dynamic completion receipt")
PY

# The existing controller releases this after its pending static launch yields the arm lock.
exec 9<>formal-controller.lock
flock 9
flock -u 6
exec 6>&-

export PYTHONPATH="$run_dir/code:$probe/code:$shared/qwen35-reader-pilot/deps/fla-0.6.0:$shared"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false PYTHONFAULTHANDLER=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
SKIPLLM_CODE_MANIFEST_SHA256=$(sha256sum code/SHA256SUMS)
export SKIPLLM_CODE_MANIFEST_SHA256="${SKIPLLM_CODE_MANIFEST_SHA256%% *}"
SKIPLLM_INPUT_MANIFEST_SHA256=$(sha256sum CONTROLS-DP4.SHA256)
export SKIPLLM_INPUT_MANIFEST_SHA256="${SKIPLLM_INPUT_MANIFEST_SHA256%% *}"
source "$run_dir/checkpoint-io-retry/activate.sh"

common=(
  --model "$shared/models/Qwen3.5-9B" --data "$run_dir/data" --frozen-schedule "$run_dir/schedule.json"
  --context 4096 --batch-math 1 --math-micro-per-step 16 --batch-fineweb 1
  --math-weight 0.8 --math-token-cap 220 --bf16-zero --zero-allgather --retain-grad-buckets
  --fla-conv-backward --chunk "$chunk" --math-pad-to-multiple "$pad" --precompute-token-indices
  --precompute-batch-counts --eval-batch 1 --seed 3417 --fused-9b-sft --retain-math-vocab-projection
  --gemm-table "$probe/dp4-sft-gemm-20261206i/scan/tuned.csv"
  --replay-micro-per-step 1 --layer-checkpoint-threshold "$checkpoint" --pipelined-adamw-gib "$resident"
  --eval-every 400 --resume-every 100 --log-every 10
)
seam=(--epochs 1 --max-steps 600 --seam-only --seam-with-math --lr 5e-5 --lr-min 5e-6
      --warmup-steps 50 --archive-steps 600)
sft=(--epochs 2 --max-steps 3916 --lr 1.5e-5 --lr-min 1.5e-6 --warmup-steps 150
     --seam-lr-scale 2.3333333333333335 --archive-steps 3916)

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
    "$py" -u code/qwen_native_skip_sft.py launch --rocm --out "$out" "${common[@]}" "$@"
  ) 8>"$out/launch.lock"
}

run_static() {
  local mode=static24_l1_16_l25_32
  run_worker static-seam --mode "$mode" --devices 0 1 2 3 "${seam[@]}"
  run_worker static24 --mode "$mode" --devices 0 1 2 3 "${sft[@]}" \
    --init-checkpoint "$run_dir/static-seam/final.pt"
}

printf '%s Starting the two control arms.\n' "$(date -Is)"
run_static &
static_pid=$!
run_worker native32 --mode native32 --devices 4 5 6 7 "${sft[@]}" &
native_pid=$!
static_status=0
native_status=0
wait "$static_pid" || static_status=$?
wait "$native_pid" || native_status=$?
printf '%s Static24 exit=%d Native32 exit=%d\n' "$(date -Is)" "$static_status" "$native_status"
(( static_status == 0 && native_status == 0 ))
