#!/bin/bash
set -euo pipefail
ulimit -c 0
cd /media/PM4500/skipllm/diamondhill-perf
py=/home/pc/anaconda3/envs/gemma4-cpu/bin/python
root=runs/parity-packed-gqa-forward
export ROCR_VISIBLE_DEVICES=4 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export PYTHONPATH="$PWD/code/gqa-matched-epilogue:$PWD/code/packed-gqa-forward:$PWD/code/vocab-mixed-production:$PWD/code/query-rope-native:$PWD/code/query-rope-fusion:$PWD/code/serial-kv-production:$PWD/code/tail-micro-validation:$PWD/code"
amd-smi process -g 6 7 --json | "$py" -c 'import json,sys; g=json.load(sys.stdin); assert len(g)==2 and not any(isinstance(p["process_info"],dict) for d in g for p in d["process_list"])'
timeout --kill-after=12s 360s "$py" -m gqa_query_split_probe \
    --library runs/parity-attention-layout-gcd6/liblayout.so --out "$root/query-split-hip4.json"
