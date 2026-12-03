#!/bin/bash
set -euo pipefail
ulimit -c 0
cd /media/PM4500/skipllm/diamondhill-perf
root=runs/parity-explicit-ck-gemm
py=/home/pc/anaconda3/envs/gemma4-cpu/bin/python
if [[ "${1:-}" == build* ]]; then
    source=ck_projection_gemm
    output=ck_projection
    if [[ "$1" == build-split ]]; then
        source=ck_split_weight_gemm
        output=ck_split_weight
    fi
    timeout 150s /usr/bin/hipcc -std=c++20 -fgpu-rdc --offload-arch=gfx90a -shared -fPIC -O3 -ferror-limit=3 \
        -I/opt/rocm/core-10.1/include "code/explicit-ck-gemm/$source.cc" -o "$root/lib$output.so" > "$root/$1.log" 2>&1
    exit
fi
library=ck_projection
options=()
case "$1" in
    48) hip=0; smi=(2 3); rows=49152 ;;
    32) hip=2; smi=(0 1); rows=32768 ;;
    split48) hip=2; smi=(0 1); rows=49152; library=ck_split_weight; options=(--split-weight --variants 0 1 2 3 4) ;;
    split32) hip=0; smi=(2 3); rows=32768; library=ck_split_weight; options=(--split-weight --variants 0 1 2 3 4) ;;
    *) exit 2 ;;
esac
amd-smi process -g "${smi[@]}" --json | python3 -c 'import json,sys; x=json.load(sys.stdin); assert len(x)==2 and not any(isinstance(p["process_info"],dict) for d in x for p in d["process_list"])'
export ROCR_VISIBLE_DEVICES="$hip" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export PYTHONPATH="$PWD/code/explicit-ck-gemm:$PWD/code/alternate-wave64-gemm:$PWD/code/tail-micro-validation:$PWD/code"
timeout --signal=TERM --kill-after=10s 160s "$py" -m ck_projection_gemm_probe \
    --library "$root/lib$library.so" --table runs/parity-large-micro-router-grain/b48-tuning-complete/tuning.csv \
    --rows "$rows" --out "$root/projections-$1.json" "${options[@]}" > "$root/projections-$1.log" 2>&1
