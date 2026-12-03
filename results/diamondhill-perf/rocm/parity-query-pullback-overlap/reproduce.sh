#!/bin/bash
set -euo pipefail
ulimit -c 0
cd /media/PM4500/skipllm/diamondhill-perf
py=/home/pc/anaconda3/envs/gemma4-cpu/bin/python
dir=runs/parity-query-pullback-overlap
hip="$1"
case "$hip" in
    0) smi=(2 3) ;;
    4) smi=(6 7) ;;
    6) smi=(4 5) ;;
    *) exit 2 ;;
esac
export ROCR_VISIBLE_DEVICES="$hip" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export PYTHONPATH="$PWD/code/ffn-direct-grad:$PWD/code/wide-query-native:$PWD/code/shared-attention-scores:$PWD/code/packed-gqa-forward:$PWD/code/ffn-stage-native:$PWD/code/vocab-mixed-production:$PWD/code/query-rope-native:$PWD/code/query-rope-fusion:$PWD/code/attention-wide-exact:$PWD/code/serial-kv-production:$PWD/code/tail-micro-validation:$PWD/code"
mkdir -p "$dir"
amd-smi process -g "${smi[@]}" --json | "$py" -c 'import json,sys; g=json.load(sys.stdin); assert len(g)==2 and not any(isinstance(p["process_info"],dict) for d in g for p in d["process_list"])'
timeout --kill-after=12s 160s "$py" -u -m query_pullback_overlap_probe \
    --library runs/parity-attention-layout-gcd6/liblayout.so --table runs/parity-ffn-strides/padded.csv \
    --out "$dir/hip$hip.json"
