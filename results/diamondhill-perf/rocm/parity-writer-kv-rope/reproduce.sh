#!/bin/bash
set -euo pipefail
ulimit -c 0
cd /media/PM4500/skipllm/diamondhill-perf
py=/home/pc/anaconda3/envs/gemma4-cpu/bin/python
root=runs/parity-writer-kv-rope
hip=$1
shift
case "$hip" in
    0) smi=(2 3) ;;
    2) smi=(0 1) ;;
    4) smi=(6 7) ;;
    6) smi=(4 5) ;;
    *) exit 2 ;;
esac
export ROCR_VISIBLE_DEVICES="$hip" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 TORCHINDUCTOR_COMPILE_THREADS=1
export PYTHONPATH="$PWD/code/writer-kv-rope:$PWD/code/vocab-mixed-production:$PWD/code/query-rope-native:$PWD/code/query-rope-fusion:$PWD/code/attention-wide-exact:$PWD/code/serial-kv-production:$PWD/code/tail-micro-validation:$PWD/code"
library=runs/parity-attention-layout-gcd6/liblayout.so

select_idle_device() {
    amd-smi process -g "${smi[@]}" --json | "$py" -c 'import json,sys; g=json.load(sys.stdin); assert len(g)==2 and not any(isinstance(p["process_info"],dict) for d in g for p in d["process_list"])'
}

mkdir -p "$root"
if [[ "$1" == operator ]]; then
    select_idle_device
    timeout --kill-after=12s 160s "$py" -m writer_kv_rope_probe --writer-kv-library "$library" \
        --writer-kv-operators "$root/operator-hip$hip.json" > "$root/operator-hip$hip.log" 2>&1
    cat "$root/operator-hip$hip.json"
    exit
fi

seed=$1
shift
steps=${WRITER_KV_STEPS:-8}
tag=
case "$steps" in
    8) warmup=3; stable=7 ;;
    32) warmup=8; stable=28; tag=32- ;;
    *) exit 2 ;;
esac
for mode in "$@"; do
    module=ddp_probe
    extra=()
    profile=()
    if [[ "$mode" == trace-* ]]; then
        profile=(rocprofv3 --selected-regions --kernel-trace --marker-trace --hip-runtime-trace --rccl-trace
                 --output-format csv --output-directory "$PWD/$root/$tag$mode-$seed-hip$hip/trace" --)
        extra+=(--probe-roctx --probe-trace-step 6)
    fi
    case "${mode#trace-}" in
        baseline) ;;
        fused) module=writer_kv_rope_probe ;;
        *) exit 2 ;;
    esac
    select_idle_device
    out="$root/$tag$mode-$seed-hip$hip"
    mkdir "$out"
    timeout --kill-after=12s 620s "${profile[@]}" "$py" -m torch.distributed.run --standalone --nproc-per-node=1 --module "$module" \
        --probe-audit "$out/audit.json" --probe-audit-step 1 --probe-cpu-init \
        --data validation-data-16m --out "$out" --benchmark --benchmark-eval --layers 36 --dynamic --deep-only-steps 0 \
        --router-group-rows 8 --compile-projections --compile-head --wave64-swiglu --stream-vocab-head --wave64-query-rope \
        --micro 48 --batch-rows 512 --head-chunk 16384 --seed "$seed" --steps "$steps" --bench-warmup "$warmup" \
        --warm-steps "$warmup" --stable-steps "$stable" --log-every 1 --eval-every 8 --memory-gib 56 \
        --tuning-table runs/parity-large-micro-router-grain/b48-tuning-complete/tuning.csv --aotriton-sequence-output \
        --aotriton-split-library "$library" --gfx90a-attention wave64-serial-kv \
        --packed-vocab-library runs/parity-vocab-fused-exact/libfused.so "${extra[@]}" > "$out/step.log" 2>&1
    cat "$out/done.json"
done
