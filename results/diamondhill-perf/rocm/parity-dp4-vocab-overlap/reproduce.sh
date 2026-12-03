#!/bin/bash
set -euo pipefail
ulimit -c 0
cd /media/PM4500/skipllm/diamondhill-perf
py=/home/pc/anaconda3/envs/gemma4-cpu/bin/python
root=runs/parity-dp4-vocab-overlap
export ROCR_VISIBLE_DEVICES=0,2,4,6 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 TORCHINDUCTOR_COMPILE_THREADS=1
export PYTHONPATH="$PWD/code/dp4-vocab-overlap:$PWD/code/ffn-padded-native:$PWD/code/vocab-mixed-production:$PWD/code/query-rope-native:$PWD/code/query-rope-fusion:$PWD/code/attention-wide-exact:$PWD/code/serial-kv-production:$PWD/code/tail-micro-validation:$PWD/code"
steps=${STEPS:-12}
audit=${AUDIT_STEP:-5}
seed=${SEED:-379}
mkdir -p "$root"
for variant in "$@"; do
    out="$root/${RUN_PREFIX:-run}-$variant"
    command=()
    env_args=()
    extra=()
    module=ddp_probe
    case "$variant" in
        default*|control) ;;
        deferred) extra=(--probe-deferred-reduction) ;;
        few-ctas) env_args=(NCCL_MAX_CTAS=4) ;;
        dda) env_args=(RCCL_DDA_ENABLE=1 RCCL_DDA_THRESHOLD=201326592 NCCL_DEBUG=INFO NCCL_DEBUG_SUBSYS=INIT,TUNING) ;;
        slice-*|early-*|abba-*)
            module=vocab_reduce_overlap_probe
            extra=(--vocab-reduce-mode "${variant%%-*}")
            [[ "$variant" != *audit* ]] || extra+=(--vocab-local-audit-step "$audit")
            if [[ "$variant" == *trace* ]]; then
                command=(rocprofv3 --selected-regions --kernel-trace --marker-trace --rccl-trace --hip-runtime-trace
                         --output-format csv --output-directory "$PWD/$out/trace" --)
                extra+=(--probe-roctx --probe-trace-steps 7 8)
            fi
            ;;
        control-trace)
            command=(rocprofv3 --selected-regions --kernel-trace --marker-trace --rccl-trace --hip-runtime-trace
                     --output-format csv --output-directory "$PWD/$out/trace" --)
            extra=(--probe-roctx --probe-trace-steps 7 8)
            ;;
        *) exit 2 ;;
    esac
    amd-smi process --json | "$py" -c 'import json,sys; g=json.load(sys.stdin); assert len(g)==8 and not any(isinstance(p["process_info"],dict) for d in g for p in d["process_list"])'
    mkdir "$out"
    timeout --kill-after=15s 260s env "${env_args[@]}" "${command[@]}" "$py" -m torch.distributed.run \
        --standalone --nproc-per-node=4 --module "$module" \
        --probe-audit "$out/audit.json" --probe-audit-step "$audit" --probe-cpu-init \
        --data validation-data-16m --out "$out" --benchmark --benchmark-eval --layers 36 --dynamic --deep-only-steps 0 \
        --router-group-rows 8 --compile-projections --compile-head --wave64-swiglu --stream-vocab-head --wave64-query-rope \
        --micro 48 --batch-rows 512 --head-chunk 16384 --seed "$seed" --steps "$steps" --bench-warmup 4 \
        --warm-steps 4 --stable-steps "$((steps - 1))" --log-every 1 --eval-every "$steps" --memory-gib 56 \
        --tuning-table runs/parity-ffn-strides/padded.csv --wave64-padded-ffn --aotriton-sequence-output \
        --aotriton-split-library runs/parity-attention-layout-gcd6/liblayout.so --gfx90a-attention wave64-serial-kv \
        --packed-vocab-library runs/parity-vocab-fused-exact/libfused.so "${extra[@]}" > "$out/step.log" 2>&1
    cat "$out/done.json"
done
