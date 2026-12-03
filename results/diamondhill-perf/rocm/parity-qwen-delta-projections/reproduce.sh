#!/bin/bash
set -euo pipefail
ulimit -c 0
cd /media/PM4500/skipllm/diamondhill-perf
py=/home/pc/anaconda3/envs/gemma4-cpu/bin/python
root=runs/parity-qwen-delta-projections
export ROCR_VISIBLE_DEVICES=4 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 TORCHINDUCTOR_COMPILE_THREADS=1
export PYTHONPATH="$PWD/code/qwen-delta-projections:$PWD/code"
amd-smi process -g 6 7 --json | "$py" -c 'import json,sys; g=json.load(sys.stdin); assert len(g)==2 and not any(isinstance(p["process_info"],dict) for d in g for p in d["process_list"])'
extra=()
output="$root/operators.json"
if [[ "${1:-}" == tuned-12288 ]]; then
    extra=(--rows 12288 --tuning runs/parity-qwen-fla-chunks/qwen-projections-hip4.csv)
    output="$root/tuned-12288-hip4.json"
fi
timeout --kill-after=12s 360s "$py" -m qwen_delta_projection_probe --out "$output" "${extra[@]}"
