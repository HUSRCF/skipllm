#!/bin/bash
set -euo pipefail
ulimit -c 0
cd /media/PM4500/skipllm/diamondhill-perf
root=runs/parity-shared-attention-scores
py=/home/pc/anaconda3/envs/gemma4-cpu/bin/python
case "${1:-0}" in
    0) hip=0; smi=(2 3) ;;
    4) hip=4; smi=(6 7) ;;
    *) exit 2 ;;
esac
amd-smi process -g "${smi[@]}" --json | python3 -c 'import json,sys; x=json.load(sys.stdin); assert len(x)==2 and not any(isinstance(p["process_info"],dict) for d in x for p in d["process_list"])'
export ROCR_VISIBLE_DEVICES="$hip" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export PYTHONPATH="$PWD/code/shared-attention-scores:$PWD/code/query-rope-fusion:$PWD/code/attention-wide-exact:$PWD/code/tail-micro-validation:$PWD/code"
shift
name="$1"
shift
timeout --signal=TERM --kill-after=12s 330s "$py" -m "${ATTENTION_PROBE_MODULE:-shared_scores_attention_probe}" \
    --library runs/parity-attention-layout-gcd6/liblayout.so --out "$root/$name.json" "$@" > "$root/$name.log" 2>&1
