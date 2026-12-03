#!/bin/bash
set -euo pipefail
ulimit -c 0
cd /media/PM4500/skipllm/diamondhill-perf
job="$1"
out=runs/parity-alternate-wave64-gemm
table=runs/parity-large-micro-router-grain/b48-tuning-complete/tuning.csv
py=/home/pc/anaconda3/envs/gemma4-cpu/bin/python
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONPATH="$PWD/code/alternate-wave64-gemm:$PWD/code/tail-micro-validation:$PWD/code"
case "$job" in
  backends) hip=0; smi=(2 3) ;;
  dw48) hip=6; smi=(4 5); rows=49152; shapes=(gate-up-dw down-dw query-dw) ;;
  direct48) hip=2; smi=(0 1); rows=49152; shapes=(gate-up-forward gate-up-dx down-forward down-dx query-forward query-dx) ;;
  dw32) hip=4; smi=(6 7); rows=32768; shapes=(gate-up-dw down-dw query-dw) ;;
  *) exit 2 ;;
esac
amd-smi process -g "${smi[@]}" --json | python3 -c 'import json,sys; x=json.load(sys.stdin); assert len(x)==2 and not any(isinstance(p["process_info"],dict) for d in x for p in d["process_list"])'
export ROCR_VISIBLE_DEVICES="$hip"
if [[ "$job" == backends ]]; then
  timeout --signal=TERM --kill-after=10s 125s "$py" -m gemm_backend_probe --table "$table" --rows 49152 32768 --out "$out/backends-projections.json" > "$out/backends-projections.log" 2>&1
  timeout --signal=TERM --kill-after=10s 125s "$py" -m gemm_backend_probe --table "$table" --head --rows 16384 --out "$out/backends-head.json" > "$out/backends-head.log" 2>&1
  exit
fi
timeout --signal=TERM --kill-after=10s 540s "$py" -m grouped_wave64_gemm_probe --table "$table" --rows "$rows" \
  --directions "${shapes[@]}" --out "$out/$job.json" > "$out/$job.log" 2>&1
jq '[.[] | {name,production_us,best:.best[0]}]' "$out/$job.json"
