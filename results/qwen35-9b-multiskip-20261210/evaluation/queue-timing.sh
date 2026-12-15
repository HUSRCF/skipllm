#!/usr/bin/env bash
set -euo pipefail
out="$(cd -- "$(dirname -- "$0")" && pwd)"
until test -f "$out/arms/four-gear-online/complete.json"; do
  if ! tmux has-session -t '=skipllm-9b-four-gear-online' 2>/dev/null; then
    test -f "$out/arms/four-gear-online/complete.json" && break
    echo "Online evaluation exited without completing. Inspect its controller log before timing."
    exit 1
  fi
  sleep 30
done
exec /data/zhuoxu/miniconda3/envs/aris-vllm/bin/python -u qwen_9b_multiskip_eval.py timing --out "$out" --devices 2 3 4 5 6 7
