#!/bin/bash
set -euo pipefail
ulimit -c 0
cd /media/PM4500/skipllm/diamondhill-perf
export ROCR_VISIBLE_DEVICES=0 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 TORCHINDUCTOR_COMPILE_THREADS=1
export PYTHONPATH="$PWD/code/serial-kv-production:$PWD/code/tail-micro-validation:$PWD/code"
py=/home/pc/anaconda3/envs/gemma4-cpu/bin/python
run() {
 local name="$1" batch="$2"
 shift 2
 local out="runs/parity-aotriton-schedule/$name"
 amd-smi process -g 2 3 --json | python3 -c 'import json,sys;x=json.load(sys.stdin);assert len(x)==2 and not any(isinstance(p,dict) and isinstance(p.get("process_info"),dict) for v in x for p in v["process_list"])'
 mkdir "$out"
 local launcher=() marks=()
 if [[ "$name" == entry-fallback ]]; then
    launcher=(rocprofv3 --selected-regions --kernel-trace --marker-trace --output-format csv --output-directory "$PWD/$out/trace" --)
    marks=(--probe-roctx --probe-trace-step 4)
 fi
 timeout --signal=TERM --kill-after=12s 245s "${launcher[@]}" "$py" -m torch.distributed.run --standalone --nproc-per-node=1 \
   --module ddp_probe --probe-audit "$out/audit.json" --probe-audit-step 1 --probe-cpu-init "${marks[@]}" \
   --data validation-data-16m --out "$out" --benchmark --layers 36 --dynamic --deep-only-steps 0 \
   --router-group-rows 8 --compile-projections --compile-head --wave64-swiglu --micro 48 --batch-rows "$batch" --head-chunk 16384 \
   --steps 6 --bench-warmup 3 --warm-steps 3 --stable-steps 5 --log-every 1 --memory-gib 58 \
   --tuning-table runs/parity-large-micro-router-grain/b48-tuning-complete/tuning.csv \
   --aotriton-sequence-output --aotriton-split-library runs/parity-attention-layout-gcd6/liblayout.so "$@" > "$out/step.log" 2>&1
 cat "$out/done.json"
}
run entry-base 128
run entry-serial-kv 128 --gfx90a-attention wave64-serial-kv
run entry-fallback 64 --gfx90a-attention wave64-serial-kv
