#!/bin/bash
set -euo pipefail
ulimit -c 0
cd /media/PM4500/skipllm/diamondhill-perf
py=/home/pc/anaconda3/envs/gemma4-cpu/bin/python
root=runs/parity-packed-gqa-forward
hip="$1"
batch="$2"
extra=()
name="b$batch-hip$hip"
if [[ "${3:-}" == match ]]; then
    extra=(--match-epilogue)
    name="matched-b$batch-hip$hip"
fi
case "$hip" in
    0) smi=(2 3) ;;
    2) smi=(0 1) ;;
    4) smi=(6 7) ;;
    6) smi=(4 5) ;;
    *) exit 2 ;;
esac
export ROCR_VISIBLE_DEVICES="$hip" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export PYTHONPATH="$PWD/code/gqa-matched-epilogue:$PWD/code/packed-gqa-forward:$PWD/code/serial-kv-production:$PWD/code/tail-micro-validation:$PWD/code"
amd-smi process -g "${smi[@]}" --json | "$py" -c 'import json,sys; g=json.load(sys.stdin); assert len(g)==2 and not any(isinstance(p["process_info"],dict) for d in g for p in d["process_list"])'
timeout --kill-after=12s 360s "$py" -m packed_gqa_forward_probe --batch "$batch" \
    --library runs/parity-attention-layout-gcd6/liblayout.so --out "$root/$name.json" "${extra[@]}"
