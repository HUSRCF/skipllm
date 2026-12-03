#!/bin/bash
set -euo pipefail
ulimit -c 0
cd /media/PM4500/skipllm/diamondhill-perf
batch="$1"
case "$batch" in
  48) hip=0; smi=(2 3) ;;
  32) hip=6; smi=(4 5) ;;
  *) exit 2 ;;
esac
amd-smi process -g "${smi[@]}" --json | python3 -c 'import json,sys; x=json.load(sys.stdin); assert len(x)==2 and not any(isinstance(p["process_info"],dict) for d in x for p in d["process_list"])'
export ROCR_VISIBLE_DEVICES="$hip" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export PYTHONPATH="$PWD/code/exact-attention-tiles:$PWD/code/attention-wide-exact:$PWD/code/aotriton-schedule:$PWD/code/tail-micro-validation:$PWD/code"
out="runs/parity-attention-wide-tiles/layout-$batch"
timeout --signal=TERM --kill-after=10s 350s /home/pc/anaconda3/envs/gemma4-cpu/bin/python -m attention_exact_tile_probe \
  --batch "$batch" --direction kv --matrix-layouts --library runs/parity-attention-layout-gcd6/liblayout.so \
  --out "$out.json" > "$out.log" 2>&1
jq '{batch, baseline:.candidates[0], best:([.candidates[] | select(.bitwise_equal)] | sort_by(.us) | .[0:4])}' "$out.json"
