#!/bin/bash
set -euo pipefail
ulimit -c 0
cd /media/PM4500/skipllm/diamondhill-perf
out=runs/parity-rmsnorm-schedule
src=code/rmsnorm-schedule
py=/home/pc/anaconda3/envs/gemma4-cpu/bin/python
export ROCR_VISIBLE_DEVICES=4 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 TORCHINDUCTOR_COMPILE_THREADS=1
export PYTHONPATH="$PWD/$src:$PWD/code/query-rope-native:$PWD/code/attention-wide-exact:$PWD/code/tail-micro-validation:$PWD/code"
export TRITON_CACHE_DIR="$PWD/$out/triton"
amd-smi process -g 6 7 --json | python3 -c 'import json,sys; x=json.load(sys.stdin); assert len(x)==2 and not any(isinstance(p["process_info"],dict) for d in x for p in d["process_list"])'
timeout --kill-after=12s 260s "$py" -m rmsnorm_schedule_probe --cache /tmp/torchinductor_pc \
    --out "$out/operators.json" > "$out/operators.log" 2>&1
