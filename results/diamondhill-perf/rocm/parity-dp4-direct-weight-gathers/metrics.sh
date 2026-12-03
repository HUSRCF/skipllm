#!/bin/bash
set -euo pipefail
ulimit -c 0
cd /media/PM4500/skipllm/diamondhill-perf
root=runs/parity-dp4-direct-weight-gathers
py=/home/pc/anaconda3/envs/gemma4-cpu/bin/python
export ROCR_VISIBLE_DEVICES=0,1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 TORCHINDUCTOR_COMPILE_THREADS=1
export PYTHONPATH="$PWD/code/overlap-metrics:$PWD/code/vocab-fused-exact-native:$PWD/code/query-rope-native:$PWD/code/query-rope-fusion:$PWD/code/attention-wide-exact:$PWD/code/serial-kv-production:$PWD/code/tail-micro-validation:$PWD/code"

run() {
    local out="$root/metrics-$1"
    shift
    amd-smi process -g 2 3 --json | "$py" -c 'import json,sys;x=json.load(sys.stdin);assert len(x)==2 and not any(isinstance(p["process_info"],dict) for d in x for p in d["process_list"])'
    mkdir "$out"
    timeout --kill-after=12s 150s "$py" -m torch.distributed.run --standalone --nproc-per-node=2 --module ddp_probe \
        --probe-audit "$out/audit.json" --probe-audit-step 3 --probe-cpu-init \
        --data validation-data-16m --out "$out" --benchmark --benchmark-eval --layers 36 --dynamic --deep-only-steps 0 \
        --router-group-rows 8 --compile-projections --compile-head --wave64-swiglu --stream-vocab-head --wave64-query-rope \
        --micro 32 --batch-rows 128 --head-chunk 16384 --seed 379 --steps 24 --bench-warmup 4 \
        --warm-steps 4 --stable-steps 21 --log-every 1 --eval-every 24 --memory-gib 56 \
        --tuning-table runs/parity-large-micro-router-grain/b48-tuning-complete/tuning.csv --aotriton-sequence-output \
        --aotriton-split-library runs/parity-attention-layout-gcd6/liblayout.so --gfx90a-attention wave64-serial-kv \
        --packed-vocab-library runs/parity-vocab-fused-exact/libfused.so "$@" > "$out/step.log" 2>&1
    cat "$out/done.json"
}

run default-first
run overlap --probe-overlap-metrics
run default-last
