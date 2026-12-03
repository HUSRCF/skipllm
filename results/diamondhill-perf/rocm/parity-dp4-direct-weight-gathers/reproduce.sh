#!/bin/bash
set -euo pipefail
ulimit -c 0
cd /media/PM4500/skipllm/diamondhill-perf
root=runs/parity-dp4-direct-weight-gathers
py=/home/pc/anaconda3/envs/gemma4-cpu/bin/python
export ROCR_VISIBLE_DEVICES=2,3,4,5 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 TORCHINDUCTOR_COMPILE_THREADS=1
export PYTHONPATH="$PWD/code/dp4-direct-weight-gathers:$PWD/code/vocab-fused-exact-native:$PWD/code/query-rope-native:$PWD/code/query-rope-fusion:$PWD/code/attention-wide-exact:$PWD/code/serial-kv-production:$PWD/code/tail-micro-validation:$PWD/code"

run() {
    local stage="$1" mode="$2" steps="$3" warm="$4" audit="$5"
    local out="$root/$stage-$mode"
    local flags=()
    local profile=()
    if [[ "$mode" != default* ]]; then
        flags=(--probe-sharded-adam "$mode")
    fi
    amd-smi process -g 0 1 6 7 --json | "$py" -c 'import json,sys;x=json.load(sys.stdin);assert len(x)==4 and not any(isinstance(p["process_info"],dict) for d in x for p in d["process_list"])'
    mkdir "$out"
    if [[ "$stage" == trace ]]; then
        profile=(rocprofv3 --selected-regions --kernel-trace --marker-trace --hip-runtime-trace --rccl-trace
                 --output-format csv --output-directory "$PWD/$out/trace" --)
        flags+=(--probe-roctx --probe-trace-step 5)
    fi
    timeout --kill-after=12s 250s "${profile[@]}" "$py" -m torch.distributed.run --standalone --nproc-per-node=4 --module ddp_probe \
        --probe-audit "$out/audit.json" --probe-audit-step "$audit" --probe-cpu-init \
        --data validation-data-16m --out "$out" --benchmark --benchmark-eval --layers 36 --dynamic --deep-only-steps 0 \
        --router-group-rows 8 --compile-projections --compile-head --wave64-swiglu --stream-vocab-head --wave64-query-rope \
        --micro 48 --batch-rows 512 --head-chunk 16384 --seed 379 --steps "$steps" --bench-warmup "$warm" \
        --warm-steps "$warm" --stable-steps "$((steps - 4))" --log-every 1 --eval-every 8 --memory-gib 56 \
        --tuning-table runs/parity-large-micro-router-grain/b48-tuning-complete/tuning.csv --aotriton-sequence-output \
        --aotriton-split-library runs/parity-attention-layout-gcd6/liblayout.so --gfx90a-attention wave64-serial-kv \
        --packed-vocab-library runs/parity-vocab-fused-exact/libfused.so "${flags[@]}" > "$out/step.log" 2>&1
    cat "$out/done.json"
}

case "${1:-}" in
    audit)
        run audit overlap 8 2 3
        run audit overlap-direct 8 2 3
        ;;
    timing)
        run timing default-first 20 4 3
        run timing overlap-direct-abba 20 4 3
        run timing default-last 20 4 3
        ;;
    trace)
        run trace overlap 6 2 3
        run trace overlap-direct 6 2 3
        ;;
    *) exit 2 ;;
esac
