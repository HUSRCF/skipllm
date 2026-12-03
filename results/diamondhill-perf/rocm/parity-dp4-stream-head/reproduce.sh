#!/bin/bash
set -euo pipefail
ulimit -c 0
cd /media/PM4500/skipllm/diamondhill-perf
export ROCR_VISIBLE_DEVICES=2,3,4,5 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 TORCHINDUCTOR_COMPILE_THREADS=1
export HSA_NO_SCRATCH_RECLAIM=1 PYTHONPATH="$PWD/code/attention-wide-exact:$PWD/code/serial-kv-production:$PWD/code/tail-micro-validation:$PWD/code"
root=runs/parity-dp4-stream-head
run() {
  local out="$root/$1" micro="$2"
  shift 2
  amd-smi process -g 0 1 6 7 --json | python3 -c 'import json,sys; x=json.load(sys.stdin); assert len(x)==4 and not any(isinstance(p["process_info"],dict) for d in x for p in d["process_list"])'
  mkdir "$out"
  timeout --signal=TERM --kill-after=12s 230s /home/pc/anaconda3/envs/gemma4-cpu/bin/python -m torch.distributed.run \
    --standalone --nproc-per-node=4 --module ddp_probe --probe-audit "$out/audit.json" --probe-audit-step 2 --probe-cpu-init \
    --data validation-data-16m --out "$out" --benchmark --benchmark-eval --layers 36 --dynamic --deep-only-steps 0 --router-group-rows 8 \
    --compile-projections --compile-head --wave64-swiglu --micro "$micro" --batch-rows 512 --head-chunk 16384 --seed 379 \
    --steps 12 --bench-warmup 4 --warm-steps 4 --stable-steps 11 --log-every 1 --eval-every 6 --memory-gib 58.5 \
    --tuning-table runs/parity-large-micro-router-grain/b48-tuning-complete/tuning.csv --aotriton-sequence-output \
    --aotriton-split-library runs/parity-attention-layout-gcd6/liblayout.so --gfx90a-attention wave64-serial-kv "$@" \
    > "$out/step.log" 2>&1
  cat "$out/done.json"
}
if (($#)); then
  run "$@"
else
  run b32 32
  run b32-stream 32 --stream-vocab-head
  run b48-stream 48 --stream-vocab-head
fi
