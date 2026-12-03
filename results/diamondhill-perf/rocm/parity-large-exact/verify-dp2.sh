#!/bin/bash
set -euo pipefail
ulimit -c 0
cd /media/PM4500/skipllm/diamondhill-perf
export ROCR_VISIBLE_DEVICES=4,5 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 TORCHINDUCTOR_COMPILE_THREADS=1
export HSA_NO_SCRATCH_RECLAIM=1 PYTHONPATH="$PWD/code/attention-wide-exact:$PWD/code/serial-kv-production:$PWD/code/tail-micro-validation:$PWD/code"
root=runs/parity-large-exact
run() {
  local out="$root/$1"
  shift
  amd-smi process -g 6 7 --json | python3 -c 'import json,sys; x=json.load(sys.stdin); assert len(x)==2 and not any(isinstance(p["process_info"],dict) for d in x for p in d["process_list"])'
  mkdir "$out"
  timeout --signal=TERM --kill-after=12s 220s /home/pc/anaconda3/envs/gemma4-cpu/bin/python -m torch.distributed.run \
    --standalone --nproc-per-node=2 --module ddp_probe --probe-audit "$out/audit.json" --probe-audit-step 2 --probe-cpu-init \
    --data validation-data-16m --out "$out" --benchmark --layers 36 --dynamic --deep-only-steps 1 --router-group-rows 8 \
    --compile-projections --compile-head --wave64-swiglu --micro 32 --batch-rows 128 --head-chunk 8192 \
    --steps 4 --bench-warmup 2 --warm-steps 2 --stable-steps 3 --log-every 1 --memory-gib 55 \
    --tuning-table runs/parity-large-micro-router-grain/b48-tuning-complete/tuning.csv --aotriton-sequence-output \
    --aotriton-split-library runs/parity-attention-layout-gcd6/liblayout.so --gfx90a-attention wave64-serial-kv "$@" \
    > "$out/step.log" 2>&1
  cat "$out/done.json"
}
run dp2-control
run dp2-stream --stream-vocab-head
