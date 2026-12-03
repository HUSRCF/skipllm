#!/bin/bash
set -euo pipefail
ulimit -c 0
cd /media/PM4500/skipllm/diamondhill-perf
mode="$1"
flags=()
case "$mode" in
  kv) direction=kv; hip=0; smi=(2 3) ;;
  q) direction=q; hip=6; smi=(4 5) ;;
  split) direction=kv; hip=6; smi=(4 5); flags=(--split-kv) ;;
  *) exit 2 ;;
esac
export ROCR_VISIBLE_DEVICES="$hip" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export PYTHONPATH="$PWD/code/exact-attention-tiles:$PWD/code/attention-wide-exact:$PWD/code/aotriton-schedule:$PWD/code/tail-micro-validation:$PWD/code"
root=runs/parity-attention-wide-tiles
for batch in 48 32; do
  amd-smi process -g "${smi[@]}" --json | python3 -c 'import json,sys; x=json.load(sys.stdin); assert len(x)==2 and not any(isinstance(p["process_info"],dict) for d in x for p in d["process_list"])'
  timeout --signal=TERM --kill-after=10s 350s /home/pc/anaconda3/envs/gemma4-cpu/bin/python -m attention_exact_tile_probe \
    --batch "$batch" --direction "$direction" --library runs/parity-attention-layout-gcd6/liblayout.so "${flags[@]}" \
    --out "$root/$mode-$batch.json" > "$root/$mode-$batch.log" 2>&1
  jq 'if has("split_us") then {batch,combined_baseline_us,split_us,bitwise_equal}
      else {batch,direction,baseline,best:([.candidates[] | select(.bitwise_equal)] | sort_by(.us) | .[0:3])} end' \
      "$root/$mode-$batch.json"
done
