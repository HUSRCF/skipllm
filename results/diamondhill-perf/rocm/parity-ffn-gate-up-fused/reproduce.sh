#!/bin/bash
set -euo pipefail
ulimit -c 0
cd /media/PM4500/skipllm/diamondhill-perf
hip="${1:-4}"
case "$hip" in
    0) smi=(2 3) ;;
    4) smi=(6 7) ;;
    6) smi=(4 5) ;;
    *) exit 2 ;;
esac
py=/home/pc/anaconda3/envs/gemma4-cpu/bin/python
export ROCR_VISIBLE_DEVICES="$hip" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export PYTHONPATH="$PWD/code/ffn-gate-up-fused:$PWD/code/vocab-transpose:$PWD/code/vocab-layout-scan:$PWD/code/swiglu-vector-layout:$PWD/code/ffn-strides:$PWD/code/gemm-all-algorithms:$PWD/code/tail-micro-validation:$PWD/code"
amd-smi process -g "${smi[@]}" --json | "$py" -c 'import json,sys; g=json.load(sys.stdin); assert len(g)==2 and not any(isinstance(p["process_info"],dict) for d in g for p in d["process_list"])'
root=runs/parity-ffn-gate-up-fused
mkdir -p "$root"
timeout --kill-after=12s 420s "$py" -u -m gluon_gate_up_forward_probe \
    --out "$root/forward-hip$hip.json" --table runs/parity-ffn-strides/padded.csv
