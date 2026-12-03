#!/bin/bash
set -euo pipefail
ulimit -c 0
cd /media/PM4500/skipllm/diamondhill-perf
py=/home/pc/anaconda3/envs/gemma4-cpu/bin/python
root=runs/parity-ddp-bucket-packing
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 TORCHINDUCTOR_COMPILE_THREADS=1
export PYTHONPATH="$PWD/code/ddp-bucket-packing:$PWD/code/vocab-mixed-production:$PWD/code/vocab-fused-exact-native:$PWD/code/query-rope-native:$PWD/code/query-rope-fusion:$PWD/code/attention-wide-exact:$PWD/code/serial-kv-production:$PWD/code/tail-micro-validation:$PWD/code"

layout=${1:?Use dp2 or dp4}
shift
case "$layout" in
    dp2) export ROCR_VISIBLE_DEVICES=4,5; ranks=2; monitor=(6 7) ;;
    dp4) export ROCR_VISIBLE_DEVICES=2,3,6,7; ranks=4; monitor=(0 1 4 5) ;;
    dp2-replica) export ROCR_VISIBLE_DEVICES=0,1; ranks=2; monitor=(2 3) ;;
    *) exit 2 ;;
esac

mkdir -p "$root"
for variant in "$@"; do
    extra=()
    trace=()
    steps=12
    case "$variant" in
        control-*) ;;
        copy) extra=(--probe-batched-grad-copy) ;;
        copy-views) extra=(--probe-batched-grad-copy --probe-reuse-grad-views) ;;
        clip) extra=(--probe-overlap-clip-norm) ;;
        caps8) extra=(--probe-bucket-caps-mib 8) ;;
        copy-caps8) extra=(--probe-batched-grad-copy --probe-bucket-caps-mib 8) ;;
        local)
            [[ "$layout" == dp2-replica ]]
            extra=(--probe-local-buckets)
            ;;
        trace-control|trace-copy|trace-clip)
            steps=7
            extra=(--probe-roctx --probe-trace-step 6)
            if [[ "$variant" == trace-copy ]]; then extra+=(--probe-batched-grad-copy); fi
            if [[ "$variant" == trace-clip ]]; then extra+=(--probe-overlap-clip-norm); fi
            trace=(rocprofv3 --selected-regions --kernel-trace --marker-trace --rccl-trace --hip-runtime-trace --output-format csv)
            ;;
        *) exit 2 ;;
    esac
    if [[ "$layout" == dp2-replica ]]; then extra+=(--probe-replicated-input); fi
    out="$root/$layout-$variant"
    amd-smi process -g "${monitor[@]}" --json | "$py" -c 'import json,sys; g=json.load(sys.stdin); assert g and len(g)==int(sys.argv[1]); assert not any(isinstance(p["process_info"],dict) for d in g for p in d["process_list"])' "$ranks"
    mkdir "$out"
    if (( ${#trace[@]} )); then trace+=(--output-directory "$PWD/$out/trace" --); fi
    timeout --kill-after=12s 240s "${trace[@]}" "$py" -m torch.distributed.run --standalone --nproc-per-node="$ranks" --module ddp_probe \
        --probe-audit "$out/audit.json" --probe-audit-step 3 --probe-cpu-init \
        --data validation-data-16m --out "$out" --benchmark --benchmark-eval --layers 36 --dynamic --deep-only-steps 0 \
        --router-group-rows 8 --compile-projections --compile-head --wave64-swiglu --stream-vocab-head --wave64-query-rope \
        --micro 48 --batch-rows "$((128 * ranks))" --head-chunk 16384 --seed 379 --steps "$steps" --bench-warmup 4 \
        --warm-steps 4 --stable-steps "$((steps - 2))" --log-every 1 --eval-every "$steps" --memory-gib 56 \
        --tuning-table runs/parity-large-micro-router-grain/b48-tuning-complete/tuning.csv --aotriton-sequence-output \
        --aotriton-split-library runs/parity-attention-layout-gcd6/liblayout.so --gfx90a-attention wave64-serial-kv \
        --packed-vocab-library runs/parity-vocab-fused-exact/libfused.so "${extra[@]}" > "$out/step.log" 2>&1
    cat "$out/done.json"
done
