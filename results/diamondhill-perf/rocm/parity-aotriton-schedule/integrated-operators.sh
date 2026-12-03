#!/bin/bash
set -euo pipefail
ulimit -c 0
cd /media/PM4500/skipllm/diamondhill-perf
amd-smi process -g 2 3 --json | python3 -c 'import json,sys;x=json.load(sys.stdin);assert len(x)==2 and not any(isinstance(p,dict) and isinstance(p.get("process_info"),dict) for v in x for p in v["process_list"])'
out=runs/parity-aotriton-schedule
export ROCR_VISIBLE_DEVICES=0 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 TORCHINDUCTOR_COMPILE_THREADS=1
export PYTHONPATH="$PWD/code/serial-kv-production:$PWD/code/aotriton-schedule:$PWD/code/attention-tile-order:$PWD/code/attention-production:$PWD/code/tail-micro-validation:$PWD/code"
timeout --signal=TERM --kill-after=12s 240s /home/pc/anaconda3/envs/gemma4-cpu/bin/python -m aotriton_dense_packing_probe \
  --source "$PWD/code/upstream-aotriton-0112/tritonsrc" --library runs/parity-attention-layout-gcd6/liblayout.so \
  --integrated --out "$out/integrated.json" > "$out/integrated.log" 2>&1
