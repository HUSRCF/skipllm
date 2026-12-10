#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
trap 'status=$?; printf "%s\n" "$status" > overall-writer' EXIT
python3 instrument_writer.py

run_writer() {
  local name=$1 layers=$2
  bash run_context.sh 4096 4096 "$name" 9 --max-steps 6 --benchmark-warmup 2 \
    --retain-replay-vocab-rows 4096 --retain-replay-writer-layers "$layers"
}

is_oom() {
  grep -Eqi '(OutOfMemoryError|HIP out of memory|CUDA out of memory)' "$1.log"
}

if run_writer writer-8 8; then
  if ! run_writer writer-16 16; then is_oom writer-16; fi
else
  is_oom writer-8
  if ! run_writer writer-4 4; then is_oom writer-4; fi
fi
run_writer control 0
