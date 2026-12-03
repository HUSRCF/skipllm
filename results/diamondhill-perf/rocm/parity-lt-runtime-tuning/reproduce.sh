#!/bin/bash
set -euo pipefail
ulimit -c 0
cd /media/PM4500/skipllm/diamondhill-perf
hip="$1"
rows="$2"
workload="$3"
shift 3
case "$hip" in
    0) smi=(2 3) ;;
    2) smi=(0 1) ;;
    4) smi=(6 7) ;;
    6) smi=(4 5) ;;
    *) exit 2 ;;
esac
py=/home/pc/anaconda3/envs/gemma4-cpu/bin/python
amd-smi process -g "${smi[@]}" --json | "$py" -c 'import json,sys; g=json.load(sys.stdin); assert len(g)==2 and not any(isinstance(p["process_info"],dict) for d in g for p in d["process_list"])'
export ROCR_VISIBLE_DEVICES="$hip" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export PYTHONPATH="$PWD/code/lt-runtime-tuning:$PWD/code/ffn-strides:$PWD/code/gemm-all-algorithms:$PWD/code"
root=runs/parity-lt-runtime-tuning
extra=()
algorithms="runs/parity-gemm-all-algorithms/$rows.json"
base=runs/parity-ffn-strides/padded.csv
if [[ "$workload" == vocabulary ]]; then
    algorithms=runs/parity-gemm-all-algorithms/vocabulary.json
    extra=(--vocabulary)
fi
if [[ "${TRAIN_LAYOUT:-0}" == 1 ]]; then extra+=(--training-layout); fi
timeout --kill-after=12s 470s "$py" -m lt_runtime_tuning_probe --library "$root/libtune.so" \
    --base "$base" --algorithms "$algorithms" --rows "$rows" --directions "$@" \
    --out "$root/$workload-$rows-hip$hip${RESULT_SUFFIX:-}.json" "${extra[@]}"
