#!/bin/bash
set -euo pipefail
ulimit -c 0
cd /media/PM4500/skipllm/diamondhill-perf
hip="$1"
case "$hip" in
    0) smi=(2 3) ;;
    2) smi=(0 1) ;;
    4) smi=(6 7) ;;
    6) smi=(4 5) ;;
    *) exit 2 ;;
esac
py=/home/pc/anaconda3/envs/gemma4-cpu/bin/python
source_dir="$PWD/code/lt-grouped-weight-grads"
root=runs/parity-lt-runtime-tuning
amd-smi process -g "${smi[@]}" --json | "$py" -c 'import json,sys; g=json.load(sys.stdin); assert len(g)==2 and not any(isinstance(p["process_info"],dict) for d in g for p in d["process_list"])'
export ROCR_VISIBLE_DEVICES="$hip" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export PYTHONPATH="$source_dir:$PWD/code/lt-runtime-tuning:$PWD/code/gemm-all-algorithms:$PWD/code/ffn-strides:$PWD/code"
/opt/rocm/bin/hipcc -O3 -shared -fPIC --offload-arch=gfx90a "$source_dir/vocab_lt_scan.cc" \
    -lhipblaslt -o "$root/liblt-grouped-weight-grad-hip$hip.so"
amd-smi process -g "${smi[@]}" --json | "$py" -c 'import json,sys; g=json.load(sys.stdin); assert len(g)==2 and not any(isinstance(p["process_info"],dict) for d in g for p in d["process_list"])'
timeout --kill-after=12s 250s "$py" -m projection_grouped_lt_probe \
    --table runs/parity-ffn-strides/padded.csv --library "$root/liblt-grouped-weight-grad-hip$hip.so" \
    --out "$root/grouped-weight-grad-hip$hip.json"
