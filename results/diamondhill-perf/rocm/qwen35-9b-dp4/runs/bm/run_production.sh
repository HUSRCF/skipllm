#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
trap 'status=$?; printf "%s\n" "$status" > overall-production' EXIT
python3 instrument_production.py
sha256sum *.py run_context.sh run_production.sh > measured-source.sha256
python_bin=/home/pc/anaconda3/envs/gemma4-cpu/bin/python
root=/media/PM4500/skipllm
base=$root/results/qwen35-9b-native-probe-20261206
export PYTHONPATH="$PWD:$base/code:$root/qwen35-reader-pilot/deps/fla-0.6.0:$root"
if "$python_bin" qwen_native_skip_sft.py launch --rocm --devices 0 1 2 3 --mode dyn20_32 \
  --model "$root/models/Qwen3.5-9B" --data "$PWD/data/4096" --out "$PWD/invalid" \
  --fused-9b-sft > invalid.log 2>&1; then
    exit 1
fi
rg -q -- '--fused-9b-sft requires --paired-replay-vocab-input-gradient' invalid.log
"$python_bin" check_forward_order.py
common=(--retain-replay-vocab-rows 4096 --router-mask-warmup 1 --fused-replay-vocab-gradient
  --paired-replay-vocab-gradient --paired-replay-vocab-input-gradient)
bash run_context.sh 4096 4096 fused 9 "${common[@]}" --max-steps 8 --benchmark-warmup 2 --fused-9b-sft
bash run_context.sh 4096 4096 reference 9 "${common[@]}" --max-steps 8 --benchmark-warmup 2
python3 - <<'PY'
import json
from pathlib import Path

readings = [json.loads(Path(name, "benchmark.json").read_text()) for name in ("reference", "fused")]
if readings[0]["full_weights_sha256"] != readings[1]["full_weights_sha256"]:
    raise SystemExit("Production fast path changed terminal BF16 weights")
PY
bash run_context.sh 4096 4096-stress stress 9 "${common[@]}" --max-steps 4 --benchmark-warmup 1 --fused-9b-sft
