#!/bin/bash
set -euo pipefail
ulimit -c 0
cd /media/PM4500/skipllm/diamondhill-perf
export ROCR_VISIBLE_DEVICES=4 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 TORCHINDUCTOR_COMPILE_THREADS=1
export PYTHONPATH="$PWD/code/tensile-solutions:$PWD/code/serial-kv-production:$PWD/code/tail-micro-validation:$PWD/code"
root=runs/parity-aotriton-forward-tiles
run() {
  local mode="$1" output="$root/$1"
  local module=streamed_vocab_probe marks=()
  if [[ "$mode" == jit ]]; then
    module=aotriton_forward_training_probe
    marks=(--forward-jit-source code/upstream-aotriton-0112/tritonsrc)
  fi
  amd-smi process -g 6 7 --json | python3 -c 'import json,sys; x=json.load(sys.stdin); assert len(x)==2 and not any(isinstance(p["process_info"],dict) for d in x for p in d["process_list"])'
  mkdir "$output"
  timeout --signal=TERM --kill-after=12s 345s /home/pc/anaconda3/envs/gemma4-cpu/bin/python -m torch.distributed.run \
    --standalone --nproc-per-node=1 --module "$module" "${marks[@]}" --stream-vocab-joint --probe-audit "$output/audit.json" \
    --probe-audit-step 1 --probe-cpu-init --data validation-data-16m --out "$output" --benchmark --benchmark-eval --seed 379 \
    --layers 36 --dynamic --deep-only-steps 0 --router-group-rows 8 --compile-projections --compile-head --wave64-swiglu \
    --micro 48 --batch-rows 512 --head-chunk 16384 --steps 6 --bench-warmup 3 --warm-steps 3 --stable-steps 5 \
    --log-every 1 --eval-every 6 --memory-gib 56 --tuning-table runs/parity-large-micro-router-grain/b48-tuning-complete/tuning.csv \
    --aotriton-sequence-output --aotriton-split-library runs/parity-attention-layout-gcd6/liblayout.so --gfx90a-attention wave64-serial-kv \
    > "$output/step.log" 2>&1
  cat "$output/done.json"
}
run original
run jit
