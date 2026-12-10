#!/usr/bin/env bash
set -e
cd "/media/PM4500/skipllm/results/qwen35-9b-native-probe-20261206/dp4-zero-production-20261207ai"
trap 'rc=$?; printf "%s\n" "$rc" > finished' EXIT
base="/media/PM4500/skipllm/results/qwen35-9b-native-probe-20261206"
out="/media/P4501/skipllm-runs/qwen35-9b-zero-production-20261207ai"
previous="/media/P4501/skipllm-runs/qwen35-9b-direct-resume-20261207ad/resumed"
python_bin=/home/pc/anaconda3/envs/gemma4-cpu/bin/python
export PYTHONPATH="$PWD:$base/code:/media/PM4500/skipllm/qwen35-reader-pilot/deps/fla-0.6.0:/media/PM4500/skipllm"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1 PYTHONFAULTHANDLER=1
common=(launch --rocm --devices 0 1 2 3 --mode dyn20_32 --model /media/PM4500/skipllm/models/Qwen3.5-9B
 --data "$base/tokenized" --context 1024 --epochs 1 --batch-math 1 --math-micro-per-step 16
 --batch-fineweb 1 --replay-micro-per-step 2 --max-steps 5 --bf16-zero --fla-conv-backward
 --precompute-batch-counts --precompute-token-indices --chunk 128 --layer-checkpoint-threshold 1024
 --math-weight 0.8 --route-deep-rate 0.3 --router-mask-warmup 0 --warmup-steps 2 --lr 1.5e-5 --lr-min 1.5e-6
 --log-every 1 --seed 3417 --reuse-oracle-kl --inter-kl-weight 0.2 --retain-grad-buckets
 --retain-math-vocab-projection --pipelined-adamw-gib 9 --eval-batch 1 --eval-every 100
 --archive-steps --gemm-table "$base/dp4-sft-gemm-20261206i/scan/tuned.csv")
if [[ "${1:-}" != "--reuse-old-to-new" ]]; then
  mkdir "$out"
  mkdir -p "$out/old-to-new/resume"
cp "$previous/resume/latest.json" "$out/old-to-new/resume/latest.json"
ln -s "$previous/resume/step-000003" "$out/old-to-new/resume/step-000003"
head -n 3 "$previous/curve.jsonl" > "$out/old-to-new/curve.jsonl"
cp "$previous/subval-step-0.json" "$out/old-to-new/subval-step-0.json"
fi
run() {
  local stage=$1
  shift
  echo "[$(date -u +%FT%TZ)] Running $stage"
  local status=0
  "$python_bin" -u qwen_native_skip_sft.py "${common[@]}" "$@" > "$stage.log" 2>&1 || status=$?
  printf '%s\n' "$status" > "$stage.exit"
  return "$status"
}
if [[ "${1:-}" == "--reuse-old-to-new" ]]; then
  test "$(cat old-to-new.exit)" = 0
else
  run old-to-new --out "$out/old-to-new" --resume-every 3 --zero-allgather
fi
"$python_bin" -u verify-production.py "$previous" "$out/old-to-new" old-to-new > old-to-new.verify.log 2>&1
run new-save --out "$out/new-to-old" --resume-every 3 --stop-after-step 3 --zero-allgather
cp "$out/new-to-old/design.json" new-save.design.json
cp "$out/new-to-old/resume/latest.json" new-save.latest.json
run new-to-old --out "$out/new-to-old" --resume-every 3
"$python_bin" -u verify-production.py "$previous" "$out/new-to-old" new-to-old > new-to-old.verify.log 2>&1
