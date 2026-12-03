#!/bin/bash
set -euo pipefail
ulimit -c 0
cd /media/PM4500/skipllm/diamondhill-perf
py=/home/pc/anaconda3/envs/gemma4-cpu/bin/python
root=runs/parity-ffn-update-pack
export ROCR_VISIBLE_DEVICES=2 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export PYTHONPATH="$PWD/code/ffn-update-pack:$PWD/code/ffn-strides:$PWD/code"
amd-smi process -g 0 1 --json | "$py" -c 'import json,sys; g=json.load(sys.stdin); assert len(g)==2 and not any(isinstance(p["process_info"],dict) for d in g for p in d["process_list"])'
/opt/rocm/bin/hipcc -O2 -shared -fPIC code/ffn-update-pack/vocab_lt_scan.cc -lhipblaslt -o "$root/libreplay.so"
for rows in 32768 49152; do
    "$py" -m ffn_stride_probe --rows "$rows" --direction gate-up-dw \
        --table runs/parity-ffn-strides/padded.csv --replay-lt-library "$root/libreplay.so" \
        --out "$root/dw-$rows.json"
done
