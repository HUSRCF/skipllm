#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
trap 'status=$?; printf "%s\n" "$status" > overall-writer-half-cache' EXIT
previous=$1
parent=$2
python3 instrument_writer.py
while kill -0 "$parent" 2>/dev/null && [[ ! -s "$previous/overall-writer" ]]; do
  sleep 8
done
[[ -s "$previous/overall-writer" && -s "$previous/control/benchmark.json" ]]
bash run_context.sh 4096 4096 writer-8-half-cache 9 \
  --max-steps 6 --benchmark-warmup 2 --retain-replay-vocab-rows 2048 --retain-replay-writer-layers 8
