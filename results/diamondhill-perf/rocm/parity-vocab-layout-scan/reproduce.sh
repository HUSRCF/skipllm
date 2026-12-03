#!/bin/bash
set -euo pipefail
ulimit -c 0
cd /media/PM4500/skipllm/diamondhill-perf
root=runs/parity-vocab-layout-scan
py=/home/pc/anaconda3/envs/gemma4-cpu/bin/python
case "$1" in
    0) smi=(2 3) ;;
    2) smi=(0 1) ;;
    4) smi=(6 7) ;;
    6) smi=(4 5) ;;
    *) exit 2 ;;
esac
flags=()
case "$2" in
    stride16) rows=(16384); strides=(50272 50304 50336 50368 50432 50560 50688 50816 51200 51328) ;;
    stride8) rows=(8192); strides=(50272 50304 50336 50368 50432 50560 50688 50816 51200 51328) ;;
    chunks) rows=(8192 16384 24576 32768 49152); strides=(50304) ;;
    padded) rows=(16384); strides=(50304 50432 50560 50688 51200); flags=(--logical-padding) ;;
    output-split) rows=(16384); strides=(50304); flags=(--splits 49152 49920 50176 50240) ;;
    chunk-numerics|accumulation) ;;
    *) exit 2 ;;
esac
amd-smi process -g "${smi[@]}" --json | "$py" -c 'import json,sys;x=json.load(sys.stdin);assert len(x)==2 and not any(isinstance(p["process_info"],dict) for d in x for p in d["process_list"])'
export ROCR_VISIBLE_DEVICES="$1" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export PYTHONPATH="$PWD/code/vocab-layout-scan:$PWD/code/gemm-all-algorithms:$PWD/code/tail-micro-validation:$PWD/code"
out="$root/$2-hip$1"
mkdir "$out"
if [[ "$2" == accumulation ]]; then
    timeout --kill-after=12s 100s "$py" -m vocab_accumulation_probe \
        --out "$out/operators.json" > "$out/operators.log" 2>&1
    exit
fi
if [[ "$2" == chunk-numerics ]]; then
    timeout --kill-after=12s 110s "$py" -m vocab_chunk_numerics \
        --base runs/parity-large-micro-router-grain/b48-tuning-complete/tuning.csv \
        --out "$out/operators.json" > "$out/operators.log" 2>&1
    exit
fi
timeout --kill-after=12s 380s "$py" -m vocab_layout_scan \
    --base runs/parity-large-micro-router-grain/b48-tuning-complete/tuning.csv \
    --library runs/parity-gemm-all-algorithms/libscan.so --algorithms 16 \
    --rows "${rows[@]}" --strides "${strides[@]}" --out "$out/operators.json" \
    --table "$out/tuning.csv" "${flags[@]}" > "$out/operators.log" 2>&1
