#!/bin/bash
set -euo pipefail
ulimit -c 0
cd /media/PM4500/skipllm/diamondhill-perf
py=/home/pc/anaconda3/envs/gemma4-cpu/bin/python
hip="$1"
rows="$2"
direction="$3"
mode="${4:-gluon}"
case "$hip" in
    0) smi=(2 3) ;;
    2) smi=(0 1) ;;
    4) smi=(6 7) ;;
    6) smi=(4 5) ;;
    *) exit 2 ;;
esac
export ROCR_VISIBLE_DEVICES="$hip" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export PYTHONPATH="$PWD/code/gluon-ffn:$PWD/code/ffn-strides:$PWD/code/gemm-all-algorithms:$PWD/code"
amd-smi process -g "${smi[@]}" --json | "$py" -c 'import json,sys; g=json.load(sys.stdin); assert len(g)==2 and not any(isinstance(p["process_info"],dict) for d in g for p in d["process_list"])'
out="runs/parity-gluon-ffn/$rows-$direction-hip$hip.json"
if [[ "$mode" == joint-layout ]]; then
    shift 4
    timeout --kill-after=12s 300s "$py" -m ffn_joint_layout_probe --rows "$rows" --directions "$direction" "$@" \
        --table runs/parity-ffn-strides/padded.csv --out "runs/parity-gluon-ffn/$rows-joint-layout-hip$hip.json"
    exit 0
fi
timeout --kill-after=12s 420s "$py" -m gluon_feedforward_gemm_probe --rows "$rows" --direction "$direction" \
    --table runs/parity-ffn-strides/padded.csv --out "$out"
