#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
trap 'status=$?; printf "%s\n" "$status" > official-finished' EXIT
parent=$1
while kill -0 "$parent" 2>/dev/null && [[ ! -s width-finished ]]; do
  sleep 8
done
[[ $(cat width-finished) == 0 ]]
budget=9
reference=2048-all
if [[ $(cat "$reference.exit") != 0 ]]; then
  reference=2048-all-budget7
  [[ $(cat "$reference.exit") == 0 ]]
  budget=7
fi
python3 - "$reference/benchmark.json" width/2048-width/benchmark.json <<'PY'
import json
from pathlib import Path
import sys

original, candidate = [json.loads(Path(path).read_text()) for path in sys.argv[1:]]
for key in ("timed_steps", "input_tokens", "supervised_tokens", "sampled_weights_sha256"):
    assert original[key] == candidate[key], key
PY
bash official/run_context.sh 2048 2048 2048-width-official "$budget" --checkpoint-interleaved-by-width
