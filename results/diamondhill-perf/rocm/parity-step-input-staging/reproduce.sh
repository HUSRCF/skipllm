#!/bin/bash
set -euo pipefail
ulimit -c 0
cd /media/PM4500/skipllm/diamondhill-perf
py=/home/pc/anaconda3/envs/gemma4-cpu/bin/python
root=runs/parity-step-input-staging
steps=${STEP_INPUT_BENCH_STEPS:-8}
case "$steps" in
    8) warmup=3; stable=7 ;;
    32) warmup=8; stable=28 ;;
    *) exit 2 ;;
esac
hip=$1
seed=$2
shift 2
case "$hip" in
    0) smi=(2 3) ;;
    4) smi=(6 7) ;;
    *) exit 2 ;;
esac
export ROCR_VISIBLE_DEVICES="$hip" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 TORCHINDUCTOR_COMPILE_THREADS=1
export PYTHONPATH="$PWD/code/staged-step-inputs:$PWD/code/dp4-rank-readiness:$PWD/code/vocab-mixed-production:$PWD/code/query-rope-native:$PWD/code/query-rope-fusion:$PWD/code/attention-wide-exact:$PWD/code/serial-kv-production:$PWD/code/tail-micro-validation:$PWD/code"

mkdir -p "$root"
for mode in "$@"; do
    flags=()
    case "$mode" in
        baseline) ;;
        staged) flags=(--stage-step-inputs) ;;
        *) exit 2 ;;
    esac
    amd-smi process -g "${smi[@]}" --json | "$py" -c 'import json,sys; g=json.load(sys.stdin); assert len(g)==2 and not any(isinstance(p["process_info"],dict) for d in g for p in d["process_list"])'
    out="$root/$steps-$mode-$seed-hip$hip"
    mkdir "$out"
    timeout --kill-after=12s 620s "$py" -m torch.distributed.run --standalone --nproc-per-node=1 --module ddp_probe \
        --probe-audit "$out/audit.json" --probe-audit-step 1 --probe-cpu-init \
        --data validation-data-16m --out "$out" --benchmark --benchmark-eval --layers 36 --dynamic --deep-only-steps 0 \
        --router-group-rows 8 --compile-projections --compile-head --wave64-swiglu --stream-vocab-head --wave64-query-rope \
        --micro 48 --batch-rows 512 --head-chunk 16384 --seed "$seed" --steps "$steps" --bench-warmup "$warmup" \
        --warm-steps "$warmup" --stable-steps "$stable" --log-every 1 --eval-every 8 --memory-gib 56 \
        --tuning-table runs/parity-large-micro-router-grain/b48-tuning-complete/tuning.csv --aotriton-sequence-output \
        --aotriton-split-library runs/parity-attention-layout-gcd6/liblayout.so --gfx90a-attention wave64-serial-kv \
        --packed-vocab-library runs/parity-vocab-fused-exact/libfused.so "${flags[@]}" > "$out/step.log" 2>&1
    cat "$out/done.json"
done
