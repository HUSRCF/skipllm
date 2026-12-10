#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
trap 'status=$?; printf "%s\n" "$status" > overall-combined' EXIT
python3 instrument_combined.py
sha256sum *.py run_context.sh run_combined.sh > sources.sha256
common=(--retain-replay-vocab-rows 4096 --router-mask-warmup 1
  --fused-replay-vocab-gradient --paired-replay-vocab-gradient --paired-replay-vocab-input-gradient)
bash run_context.sh 4096 4096 reference 9 "${common[@]}" --max-steps 8 --benchmark-warmup 2
BENCHMARK_COMBINED_OPERATORS=1 PAIRED_REPLAY_FORWARD=1 \
  bash run_context.sh 4096 4096 combined 9 "${common[@]}" --max-steps 8 --benchmark-warmup 2
python3 - <<'PY'
import json
from pathlib import Path

reference, candidate = [json.loads(Path(name, "benchmark.json").read_text()) for name in ("reference", "combined")]
if candidate["full_weights_sha256"] != reference["full_weights_sha256"]:
    raise SystemExit("Combined operator run changed terminal BF16 weights")
PY
BENCHMARK_COMBINED_OPERATORS=1 PAIRED_REPLAY_FORWARD=1 \
  bash run_context.sh 4096 4096-stress stress 9 "${common[@]}" --max-steps 4 --benchmark-warmup 1
