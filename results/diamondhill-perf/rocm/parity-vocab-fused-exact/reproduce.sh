#!/bin/bash
set -euo pipefail
ulimit -c 0
cd /media/PM4500/skipllm/diamondhill-perf
out=runs/parity-vocab-fused-exact
src=code/vocab-fused-exact
py=/home/pc/anaconda3/envs/gemma4-cpu/bin/python
export ROCR_VISIBLE_DEVICES=0 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 TORCHINDUCTOR_COMPILE_THREADS=1
export PYTHONPATH="$PWD/$src:$PWD/code/packed-vocab-ce:$PWD/code/query-rope-native:$PWD/code/attention-wide-exact:$PWD/code/tail-micro-validation:$PWD/code"
amd-smi process -g 2 3 --json | python3 -c 'import json,sys;x=json.load(sys.stdin);assert len(x)==2 and not any(isinstance(p["process_info"],dict) for d in x for p in d["process_list"])'
timeout 100s /opt/rocm/core-10.1/bin/hipcc -std=c++20 --offload-arch=gfx90a -shared -fPIC -O3 \
    -ffp-contract=off -Rpass-analysis=kernel-resource-usage "$src/fused_exact_vocab_ce.hip" \
    -o "$out/libfused.so" > "$out/build.log" 2>&1
timeout --kill-after=12s 220s "$py" -m fused_exact_vocab_ce_probe --library "$out/libfused.so" \
    --out "$out/operators.json" > "$out/operators.log" 2>&1
