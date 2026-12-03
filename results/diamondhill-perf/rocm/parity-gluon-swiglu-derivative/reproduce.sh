#!/bin/bash
set -euo pipefail
ulimit -c 0
cd /media/PM4500/skipllm/diamondhill-perf
py=/home/pc/anaconda3/envs/gemma4-cpu/bin/python
dir=runs/parity-gluon-swiglu-derivative
mkdir -p "$dir"
export ROCR_VISIBLE_DEVICES=4 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export PYTHONPATH="$PWD/code/swiglu-vector-layout:$PWD/code/gqa-matched-epilogue:$PWD/code/packed-gqa-forward:$PWD/code/ffn-stage-native:$PWD/code/vocab-mixed-production:$PWD/code/query-rope-native:$PWD/code/query-rope-fusion:$PWD/code/attention-wide-exact:$PWD/code/serial-kv-production:$PWD/code/tail-micro-validation:$PWD/code"
for scan in default-fma loads; do
    amd-smi process -g 6 7 --json | "$py" -c 'import json,sys; g=json.load(sys.stdin); assert len(g)==2 and not any(isinstance(p["process_info"],dict) for d in g for p in d["process_list"])'
    extra=()
    if [[ "$scan" == loads ]]; then extra=(--scan-loads); fi
    timeout --kill-after=10s 300s "$py" -u -m gluon_swiglu_derivative_probe "${extra[@]}" \
        --table runs/parity-ffn-strides/padded.csv --out "$dir/hip4-$scan.json" >"$dir/hip4-$scan.log" 2>&1
done
