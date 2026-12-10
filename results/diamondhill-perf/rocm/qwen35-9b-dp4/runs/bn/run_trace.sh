#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
trap 'status=$?; printf "%s\n" "$status" > overall-trace' EXIT
python3 instrument_replay_trace.py
export PYTHON_EXEC="$PWD/trace_worker.sh" REPLAY_TRACE_DIR="$PWD/trace"
chmod +x "$PYTHON_EXEC"
bash run_context.sh 4096 4096 profile 9 --max-steps 4 --benchmark-warmup 2 \
  --retain-replay-vocab-rows 4096 --router-mask-warmup 1 --fused-replay-vocab-gradient \
  --paired-replay-vocab-gradient --paired-replay-vocab-input-gradient --fused-9b-sft
