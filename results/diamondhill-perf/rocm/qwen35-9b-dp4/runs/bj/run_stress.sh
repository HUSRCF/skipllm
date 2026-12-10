#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
trap 'status=$?; printf "%s\n" "$status" > overall-stress' EXIT
while [[ ! -f overall-production ]]; do
    [[ -e "/proc/$(cat production.pid)" ]] || exit 1
    sleep 8
done
test "$(cat overall-production)" = 0
bash run_context.sh 4096 4096-stress stress 9 --max-steps 4 --benchmark-warmup 1 \
  --retain-replay-vocab-rows 4096 --router-mask-warmup 1 --fused-replay-vocab-gradient \
  --paired-replay-vocab-gradient --paired-replay-vocab-input-gradient
