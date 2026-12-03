#!/bin/bash
set -euo pipefail
ulimit -c 0
cd /media/PM4500/skipllm/diamondhill-perf
export ROCR_VISIBLE_DEVICES=6 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 TORCHINDUCTOR_COMPILE_THREADS=1
export PYTHONPATH="$PWD/code/serial-kv-production:$PWD/code/tail-micro-validation:$PWD/code"
base=runs/parity-large-micro-router-grain/b48-tuning-complete/tuning.csv
root=runs/parity-tensile-solutions
run() {
  local name="$1" table="$2" output="$root/$1"
  amd-smi process -g 4 5 --json | python3 -c 'import json,sys; x=json.load(sys.stdin); assert len(x)==2 and not any(isinstance(p["process_info"],dict) for d in x for p in d["process_list"])'
  mkdir "$output"
  timeout --signal=TERM --kill-after=12s 360s /home/pc/anaconda3/envs/gemma4-cpu/bin/python -m torch.distributed.run \
    --standalone --nproc-per-node=1 --module streamed_vocab_probe --stream-vocab-joint --probe-audit "$output/audit.json" \
    --probe-audit-step 1 --probe-cpu-init --data validation-data-16m --out "$output" --benchmark --benchmark-eval --seed 379 \
    --layers 36 --dynamic --deep-only-steps 0 --router-group-rows 8 --compile-projections --compile-head --wave64-swiglu \
    --micro 48 --batch-rows 512 --head-chunk 16384 --steps 6 --bench-warmup 3 --warm-steps 3 --stable-steps 5 \
    --log-every 1 --eval-every 6 --memory-gib 56 --tuning-table "$table" --aotriton-sequence-output \
    --aotriton-split-library runs/parity-attention-layout-gcd6/liblayout.so --gfx90a-attention wave64-serial-kv \
    > "$output/step.log" 2>&1
  cat "$output/done.json"
}
run train-baseline "$base"
run train-vocabulary "$root/vocabulary.csv"
