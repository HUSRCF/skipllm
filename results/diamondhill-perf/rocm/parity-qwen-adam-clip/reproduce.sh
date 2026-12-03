#!/bin/bash
set -euo pipefail
ulimit -c 0
cd /media/PM4500/skipllm/diamondhill-perf
py=/home/pc/anaconda3/envs/gemma4-cpu/bin/python
root=runs/parity-qwen-adam-clip
export ROCR_VISIBLE_DEVICES=0 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export PYTHONPATH="$PWD/code/qwen-adam-clip:$PWD/code"
amd-smi process -g 2 3 --json | "$py" -c 'import json,sys; g=json.load(sys.stdin); assert len(g)==2 and not any(isinstance(p["process_info"],dict) for d in g for p in d["process_list"])'
timeout --kill-after=12s 330s "$py" -m qwen_adam_clip_probe \
    --weights /media/PM4500/skipllm/qwen35-reader-pilot/pilot-mi250-fla-7h/model-only-36864/dynamic.pt \
    --out "$root/operators.json"
