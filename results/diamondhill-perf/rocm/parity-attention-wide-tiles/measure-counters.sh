#!/bin/bash
set -euo pipefail
ulimit -c 0
cd /media/PM4500/skipllm/diamondhill-perf
export ROCR_VISIBLE_DEVICES=0 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export PYTHONPATH="$PWD/code/exact-attention-tiles:$PWD/code/attention-wide-exact:$PWD/code/aotriton-schedule:$PWD/code/tail-micro-validation:$PWD/code"
root=runs/parity-attention-wide-tiles
run() {
  local name="$1" config="$2" dir="$root/$1"
  amd-smi process -g 2 3 --json | python3 -c 'import json,sys; x=json.load(sys.stdin); assert len(x)==2 and not any(isinstance(p["process_info"],dict) for d in x for p in d["process_list"])'
  mkdir "$dir"
  timeout --signal=TERM --kill-after=10s 140s rocprofv3 --output-directory "$PWD/$dir" --output-format csv \
    --kernel-include-regex '^serial_heads_dkv$' --kernel-iteration-range '[2-4]' \
    --pmc 'FETCH_SIZE L2CacheHit' --pmc 'SQ_INSTS_VALU_MFMA_BF16 SQ_VALU_MFMA_BUSY_CYCLES GRBM_GUI_ACTIVE' \
    -- /home/pc/anaconda3/envs/gemma4-cpu/bin/python -m attention_exact_tile_probe --direction kv --batch 48 \
    --library runs/parity-attention-layout-gcd6/liblayout.so --out "$dir/probe.json" --only "$config" \
    > "$dir/rocprof.log" 2>&1
}
run counters-kn32 '[32,2,32,1,1,2,16,true,1]'
run counters-kn64 '[64,2,32,1,1,1,16,false,1]'
