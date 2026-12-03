#!/bin/bash
set -euo pipefail
ulimit -c 0
cd /media/PM4500/skipllm/diamondhill-perf
py=/home/pc/anaconda3/envs/gemma4-cpu/bin/python
root=runs/parity-ffn-update-pack
hip="$1"
case "$hip" in
    0) smi=(2 3) ;;
    2) smi=(0 1) ;;
    *) exit 2 ;;
esac
export ROCR_VISIBLE_DEVICES="$hip" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export PYTHONPATH="$PWD/code/ffn-update-pack:$PWD/code/ffn-strides:$PWD/code/serial-kv-production:$PWD/code/tail-micro-validation:$PWD/code"
amd-smi process -g "${smi[@]}" --json | "$py" -c 'import json,sys; g=json.load(sys.stdin); assert len(g)==2 and not any(isinstance(p["process_info"],dict) for d in g for p in d["process_list"])'
timeout --kill-after=12s 120s "$py" -m ffn_backward_overlap_probe --base-table runs/parity-ffn-strides/padded.csv --out "$root/overlap-hip$hip.json"
