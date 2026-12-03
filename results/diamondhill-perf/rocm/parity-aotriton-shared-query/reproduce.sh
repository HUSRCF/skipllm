#!/bin/bash
set -euo pipefail
ulimit -c 0
cd /media/PM4500/skipllm/diamondhill-perf
hip="$1"
shift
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
export PYTHONPATH="$PWD/code/aotriton-shared-query:$PWD/code/upstream-aotriton-0112/tritonsrc:$PWD/code/gate-query-long:$PWD/code/gemm-all-algorithms:$PWD/code/vocab-mixed-production:$PWD/code/attention-wide-exact:$PWD/code/serial-kv-production:$PWD/code/tail-micro-validation:$PWD/code"
suffix="${OUT_SUFFIX:-hip$hip}"
timeout --kill-after=12s 380s "$py" -m aotriton_shared_query_probe \
    --library runs/parity-attention-layout-gcd6/liblayout.so --out "runs/parity-aotriton-shared-query/$suffix.json" "$@"
