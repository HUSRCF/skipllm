#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
trap 'status=$?; printf "%s\n" "$status" > overall-resident' EXIT
previous=$1
parent=$2
python3 instrument_writer.py
while kill -0 "$parent" 2>/dev/null && [[ ! -s "$previous/overall-writer-half-cache" ]]; do
  sleep 8
done
[[ -s "$previous/overall-writer-half-cache" ]]
bash run_context.sh 4096 4096 resident-11 11 \
  --max-steps 6 --benchmark-warmup 2 --retain-replay-vocab-rows 4096
