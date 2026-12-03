#!/bin/bash
set -euo pipefail
ulimit -c 0
cd /media/PM4500/skipllm/diamondhill-perf
out=runs/parity-aotriton-forward-tiles
amd-smi process -g 6 7 --json | python3 -c 'import json,sys; x=json.load(sys.stdin); assert len(x)==2 and not any(isinstance(p["process_info"],dict) for d in x for p in d["process_list"])'
export ROCR_VISIBLE_DEVICES=4 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export PYTHONPATH="$PWD/code/tensile-solutions:$PWD/code/serial-kv-production:$PWD/code/tail-micro-validation:$PWD/code"
timeout --signal=TERM --kill-after=10s 330s /home/pc/anaconda3/envs/gemma4-cpu/bin/python -m aotriton_forward_dispatch_probe \
  --retune-tiles --source code/upstream-aotriton-0112/tritonsrc --library runs/parity-attention-layout-gcd6/liblayout.so \
  --out "$out/operators.json" > "$out/operators.log" 2>&1
jq 'map({batch,baseline_us,fastest_bitwise:([.candidates[]|select(.exact_lse and .exact_output)]|sort_by(.us)|.[0])})' "$out/operators.json"
