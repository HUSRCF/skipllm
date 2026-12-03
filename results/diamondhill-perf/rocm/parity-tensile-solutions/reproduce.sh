#!/bin/bash
set -euo pipefail
ulimit -c 0
cd /media/PM4500/skipllm/diamondhill-perf
workload="$1"
shift
out=runs/parity-tensile-solutions
case "$workload" in
  projections) hip=4; smi=(6 7) ;;
  vocabulary) hip=6; smi=(4 5) ;;
  *) exit 2 ;;
esac
amd-smi process -g "${smi[@]}" --json | python3 -c 'import json,sys; x=json.load(sys.stdin); assert len(x)==2 and not any(isinstance(p["process_info"],dict) for d in x for p in d["process_list"])'
mkdir -p "$out"
export ROCR_VISIBLE_DEVICES="$hip" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export PYTHONPATH="$PWD/code/tensile-solutions:$PWD/code/tail-micro-validation:$PWD/code"
python_run=/home/pc/anaconda3/envs/gemma4-cpu/bin/python
timeout --signal=TERM --kill-after=10s 700s "$python_run" -m rocblas_gemm_scan \
  --workload "$workload" \
  --base runs/parity-large-micro-router-grain/b48-tuning-complete/tuning.csv \
  --out "$out/$workload.json" --table "$out/$workload.csv" "$@" > "$out/$workload.log" 2>&1
jq 'map({name,dimensions,baseline_us,reported,best:.best[0]})' "$out/$workload.json"
