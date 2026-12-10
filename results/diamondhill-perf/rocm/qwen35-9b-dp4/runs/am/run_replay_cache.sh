#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
trap 'status=$?; printf "%s\n" "$status" > overall-cache' EXIT
previous=$1
parent=$2
python3 instrument.py
python3 attach_replay_probe.py
while kill -0 "$parent" 2>/dev/null && [[ ! -s "$previous/overall-threshold" ]]; do
  sleep 8
done
[[ -s "$previous/overall-threshold" && -s "$previous/normal-after/benchmark.json" ]]

for rows in 2048 1024; do
  name="cache-$rows"
  if SKIPLLM_BENCH_REPLAY_CACHE_ROWS="$rows" bash run_context.sh 4096 4096 "$name" 9; then
    exit 0
  fi
  grep -Eqi '(OutOfMemoryError|HIP out of memory|CUDA out of memory)' "$name.log"
done
exit 1
