#!/bin/bash
set -euo pipefail
ulimit -c 0
cd /media/PM4500/skipllm/diamondhill-perf
root=runs/parity-ck-preshuffle
if [[ "$1" == build || "$1" == build-wide ]]; then
    target=ck_preshuffle
    define=()
    if [[ "$1" == build-wide ]]; then
        target=ck_preshuffle_wide
        define=(-DCK_PRESHUFFLE_WIDE)
    fi
    timeout 240s /usr/bin/hipcc -std=c++20 -fgpu-rdc --offload-arch=gfx90a -shared -fPIC -O3 -ferror-limit=4 \
        -I/opt/rocm/core-10.1/include "${define[@]}" code/ck-preshuffle/ck_preshuffle_projection.cc \
        -o "$root/lib$target.so" > "$root/$1.log" 2>&1
    exit
fi
case "$1" in
  0) hip=0; smi=(2 3) ;;
  4) hip=4; smi=(6 7) ;;
  *) exit 2 ;;
esac
amd-smi process -g "${smi[@]}" --json | python3 -c 'import json,sys; x=json.load(sys.stdin); assert len(x)==2 and not any(isinstance(p["process_info"],dict) for d in x for p in d["process_list"])'
export ROCR_VISIBLE_DEVICES="$hip" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export PYTHONPATH="$PWD/code/ck-preshuffle:$PWD/code/explicit-ck-gemm:$PWD/code/alternate-wave64-gemm:$PWD/code/tail-micro-validation:$PWD/code"
shift
name="$1"
shift
timeout --signal=TERM --kill-after=10s 240s /home/pc/anaconda3/envs/gemma4-cpu/bin/python -m ck_preshuffle_projection_probe \
    --library "$root/lib${PRESHUFFLE_LIBRARY:-ck_preshuffle}.so" --table runs/parity-large-micro-router-grain/b48-tuning-complete/tuning.csv \
    --out "$root/$name.json" "$@" > "$root/$name.log" 2>&1
