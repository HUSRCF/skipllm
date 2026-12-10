#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
trap 'status=$?; printf "%s\n" "$status" > overall-overlap' EXIT
export COMPACT_REPLAY_LOSS=0 AUDIT_WRITER_GRADIENT=1
common=(--max-steps 6 --benchmark-warmup 2 --retain-replay-vocab-rows 4096
  --router-mask-warmup 1 --fused-replay-vocab-gradient)
WRITER_OVERLAP=1 bash run_context.sh 4096 4096 overlap 9 "${common[@]}"
bash run_context.sh 4096 4096 reference 9 "${common[@]}"
