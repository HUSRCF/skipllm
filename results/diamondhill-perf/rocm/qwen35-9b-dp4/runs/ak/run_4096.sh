#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
trap 'status=$?; printf "%s\n" "$status" > overall-4096' EXIT
previous=$1
parent=$2
base=/media/PM4500/skipllm/results/qwen35-9b-native-probe-20261206
root=/media/PM4500/skipllm
export PYTHONPATH="$PWD:$base/code:$root/qwen35-reader-pilot/deps/fla-0.6.0:$root"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
python_bin=/home/pc/anaconda3/envs/gemma4-cpu/bin/python
"$python_bin" -u build_fixtures.py "$base/tokenized" "$PWD/data" \
  --contexts 4096 --stress-context 4096 --long-group-period 8
while kill -0 "$parent" 2>/dev/null && [[ ! -s "$previous/official-finished" ]]; do
  sleep 8
done
[[ -s "$previous/official-finished" ]]

status=0
for fixture in 4096 4096-stress; do
  success=0
  for budget in 9 7 5; do
    name="$fixture-all-budget$budget"
    if bash run_context.sh 4096 "$fixture" "$name" "$budget"; then
      success=1
      break
    fi
    if ! grep -Eqi '(OutOfMemoryError|HIP out of memory|CUDA out of memory)' "$name.log"; then
      break
    fi
  done
  if (( success == 0 )); then
    status=1
  fi
done
exit "$status"
