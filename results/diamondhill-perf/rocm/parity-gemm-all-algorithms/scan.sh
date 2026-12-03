#!/bin/bash
set -euo pipefail
cd /media/PM4500/skipllm/diamondhill-perf
smi_gpu="$1"
smi_sibling="$2"
hip_gpu="$3"
rows="$4"
amd-smi process -g "$smi_gpu" "$smi_sibling" --json | python3 -c 'import json,sys;x=json.load(sys.stdin);assert len(x)==2 and not any(isinstance(p,dict) and isinstance(p.get("process_info"),dict) for v in x for p in v["process_list"])'
out=runs/parity-gemm-all-algorithms
export ROCR_VISIBLE_DEVICES="$hip_gpu" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 TORCHINDUCTOR_COMPILE_THREADS=1
export PYTHONPATH="$PWD/code/gemm-all-algorithms:$PWD/code/tail-micro-validation:$PWD/code"
py=/home/pc/anaconda3/envs/gemma4-cpu/bin/python
timeout --signal=TERM --kill-after=12s 390s "$py" -m vocab_lt_scan --all-algorithms --algorithms 4096 --rows "$rows" \
  --workload projections --out "$out/$rows.json" --library "$out/libscan.so" \
  --base runs/parity-large-micro-router-grain/b48-tuning-complete/tuning.csv --table "$out/$rows.csv" > "$out/$rows.log" 2>&1
tail -3 "$out/$rows.log"
if [[ "$rows" == 32768 ]]; then
  timeout --signal=TERM --kill-after=12s 390s "$py" -m vocab_lt_scan --all-algorithms --algorithms 4096 --rows 8192 16384 \
    --workload vocabulary --out "$out/vocabulary.json" --library "$out/libscan.so" \
    --base runs/parity-large-micro-router-grain/b48-tuning-complete/tuning.csv --table "$out/vocabulary.csv" > "$out/vocabulary.log" 2>&1
  tail -3 "$out/vocabulary.log"
fi
