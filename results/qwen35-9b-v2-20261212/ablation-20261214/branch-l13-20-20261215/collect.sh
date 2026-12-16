#!/bin/bash
# Fetch only job metadata, excluding training examples, full archives and all checkpoint payloads.
set -euo pipefail
cd "$(dirname "$0")"
remote=DiamondHill:/media/P4501/skipllm-runs/qwen35-9b-v2-20261212/ablation-20261214/branch-l13-20-20261215
mkdir -p readings
rsync -rt --timeout=60 -e 'ssh -T -o BatchMode=yes -o ConnectTimeout=12' \
  --include='*/' --exclude='schedule.json' --exclude='*.pt' --include='*.log' --include='*.json' --include='curve.jsonl' --include='*.SHA256' --exclude='*' --prune-empty-dirs \
  "$remote/" readings/
