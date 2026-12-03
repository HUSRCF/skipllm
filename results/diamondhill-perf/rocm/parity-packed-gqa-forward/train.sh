#!/bin/bash
set -euo pipefail
ulimit -c 0
cd /media/PM4500/skipllm/diamondhill-perf
py=/home/pc/anaconda3/envs/gemma4-cpu/bin/python
root=runs/parity-packed-gqa-forward
hip="$1"
shift
case "$hip" in
    0) smi=(2 3) ;;
    2) smi=(0 1) ;;
    4) smi=(6 7) ;;
    6) smi=(4 5) ;;
    *) exit 2 ;;
esac
export ROCR_VISIBLE_DEVICES="$hip" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 TORCHINDUCTOR_COMPILE_THREADS=1
if [[ -n "${NATIVE_QUERY_STACK:-}" ]]; then export PYTHONSAFEPATH=1; fi
export PYTHONPATH="${NATIVE_QUERY_STACK:+$NATIVE_QUERY_STACK:}${AOT_SOURCE:+$AOT_SOURCE:}$PWD/code/gqa-matched-epilogue:$PWD/code/packed-gqa-forward:$PWD/code/ffn-stage-native:$PWD/code/vocab-mixed-production:$PWD/code/query-rope-native:$PWD/code/query-rope-fusion:$PWD/code/attention-wide-exact:$PWD/code/serial-kv-production:$PWD/code/tail-micro-validation:$PWD/code"
seed=${SEED:-379}
steps=${STEPS:-8}
warmup=${WARMUP:-3}
stable=${STABLE:-$((steps - 1))}
micro=${MICRO_BATCH:-48}
ffn=(--wave64-padded-ffn)
if [[ "$micro" == 32 || "$micro" == 48 ]]; then ffn+=(--wave64-stage-ffn-weights); fi
for mode in "$@"; do
    module=ddp_probe
    extra=()
    export STAGE_ALL_PROJECTIONS=0
    tuning="${TUNING_TABLE:-runs/parity-ffn-strides/padded.csv}"
    case "$mode" in
        control*) ;;
        keys32)
            module=packed_gqa_forward_train_probe
            extra=(--probe-forward-keys 32)
            ;;
        keys64)
            module=packed_gqa_forward_train_probe
            extra=(--probe-forward-keys 64)
            ;;
        matched64)
            module=packed_gqa_forward_train_probe
            extra=(--probe-forward-keys 64 --probe-forward-match)
            ;;
        split-query)
            module=packed_gqa_forward_train_probe
            extra=(--probe-split-query)
            ;;
        native-split-query)
            extra=(--wave64-split-query-mask)
            ;;
        aot-shared-query)
            module=packed_gqa_forward_train_probe
            extra=(--wave64-split-query-mask --probe-aot-shared-query
                   "${AOT_SHARED_CONFIG:-runs/parity-aotriton-shared-query/hip0-reference-mask.json}")
            ;;
        native-aot-shared-query|native-aot-vector-swiglu|native-aot-wide-query|native-aot-paired-gate-up|native-aot-paired-gate-up-32|native-aot-paired-gate-up-delta|native-aot-opaque-gate-up)
            extra=(--wave64-split-query-mask --wave64-shared-query-source
                   "${AOT_SOURCE:-$PWD/code/upstream-aotriton-0112/tritonsrc}")
            if [[ "$mode" == native-aot-vector-swiglu ]]; then module=swiglu_vector_train_probe; fi
            if [[ "$mode" == native-aot-wide-query ]]; then extra+=(--wave64-wide-query); fi
            if [[ "$mode" == native-aot-paired-gate-up* ]]; then
                module=gate_up_paired_train_probe
                extra+=(--probe-paired-gate-up --probe-gate-up-stages "${PAIRED_GATE_UP_STAGES:-2}")
                if [[ "$mode" == native-aot-paired-gate-up-32 ]]; then extra+=(--probe-gate-up-pairs 32); fi
                if [[ "$mode" == native-aot-paired-gate-up-delta ]]; then extra+=(--probe-gate-up-plus-query-delta); fi
            fi
            if [[ "$mode" == native-aot-opaque-gate-up ]]; then
                module=gate_up_paired_train_probe
                extra+=(--probe-opaque-gate-up)
            fi
            ;;
        native-aot-local-grad|native-aot-direct-ffn-grad)
            extra=(--wave64-split-query-mask --wave64-shared-query-source
                   "${AOT_SOURCE:-$PWD/code/upstream-aotriton-0112/tritonsrc}" --probe-bypass-single-rank-ddp)
            if [[ "$mode" == native-aot-direct-ffn-grad ]]; then module=ffn_accumulate_train_probe; fi
            ;;
        native-aot-column-vocab)
            module=vocab_column_train_probe
            extra=(--wave64-split-query-mask --wave64-shared-query-source
                   "${AOT_SOURCE:-$PWD/code/upstream-aotriton-0112/tritonsrc}")
            ;;
        native-aot-exact-stack|native-aot-exact-stack-fused|native-aot-exact-stack-fused-ddp)
            module=fineweb_exact_stack_probe
            extra=(--wave64-split-query-mask --wave64-shared-query-source
                   "${AOT_SOURCE:-$PWD/code/upstream-aotriton-0112/tritonsrc}")
            tuning=runs/parity-vocab-transpose/column-exact.csv
            if [[ "$mode" != native-aot-exact-stack-fused-ddp ]]; then
                extra+=(--probe-bypass-single-rank-ddp)
            fi
            if [[ "$mode" != native-aot-exact-stack ]]; then
                extra+=(--probe-vocab-partial runs/parity-vocab-partial-retention/libpartial-tail.so)
            fi
            ;;
        native-aot-real-pullback)
            module=ffn_real_pullback_probe
            extra=(--wave64-split-query-mask --wave64-shared-query-source
                   "${AOT_SOURCE:-$PWD/code/upstream-aotriton-0112/tritonsrc}")
            ;;
        native-aot-vocab-fused-tail)
            module=vocab_partial_retention_train_probe
            extra=(--wave64-split-query-mask --wave64-shared-query-source
                   "${AOT_SOURCE:-$PWD/code/upstream-aotriton-0112/tritonsrc}"
                   --probe-vocab-partial runs/parity-vocab-partial-retention/libpartial-tail.so)
            ;;
        native-aot-query-delta|native-aot-query-delta-scheduled|native-aot-kv-persistent)
            if [[ "$mode" == native-aot-query-delta* ]]; then
                module=attention_delta_train_probe
            else
                module=attention_kv_pair_train_probe
            fi
            extra=(--wave64-split-query-mask --wave64-shared-query-source
                   "${AOT_SOURCE:-$PWD/code/upstream-aotriton-0112/tritonsrc}")
            if [[ "$mode" == native-aot-query-delta-scheduled ]]; then extra+=(--probe-schedule-delta); fi
            ;;
        native-aot-residual-separate|native-aot-residual-merged)
            module=residual_next_norm_train_probe
            extra=(--wave64-split-query-mask --wave64-shared-query-source
                   "${AOT_SOURCE:-$PWD/code/upstream-aotriton-0112/tritonsrc}"
                   --probe-residual-boundary "${mode##*-}")
            ;;
        native-aot-tuned|native-aot-tuned-staged)
            extra=(--wave64-split-query-mask --wave64-shared-query-source
                   "${AOT_SOURCE:-$PWD/code/upstream-aotriton-0112/tritonsrc}")
            tuning="${CANDIDATE_TUNING_TABLE:?Set the candidate tuning table}"
            if [[ "$mode" == native-aot-tuned-staged ]]; then
                module=ffn_update_pack_probe
                export STAGE_ALL_PROJECTIONS=1
            fi
            ;;
        joined-tail|joined-ffn)
            module=paired_web_tail_probe
            if [[ "$mode" == joined-ffn ]]; then extra=(--joined-ffn-only); fi
            ;;
        padded-gate-input|padded-gate-query-mask)
            module=padded_gate_input_train_probe
            if [[ "$mode" == padded-gate-query-mask ]]; then extra=(--wave64-split-query-mask); fi
            ;;
        *) exit 2 ;;
    esac
    if [[ -n "${START_ENDPOINT:-}" ]]; then
        if [[ "$module" == ffn_update_pack_probe || "$module" == swiglu_vector_train_probe ]]; then exit 2; fi
        case "$module" in
            vocab_column_train_probe|fineweb_exact_stack_probe|ffn_real_pullback_probe|vocab_partial_retention_train_probe|gate_up_paired_train_probe|residual_next_norm_train_probe|attention_delta_train_probe|attention_kv_pair_train_probe) ;;
            *) module=packed_gqa_forward_train_probe ;;
        esac
        extra+=(--probe-endpoint "$START_ENDPOINT")
    fi
    env -u PYTHONSAFEPATH -u PYTHONPATH amd-smi process -g "${smi[@]}" --json | "$py" -c 'import json,sys; g=json.load(sys.stdin); assert len(g)==2 and not any(isinstance(p["process_info"],dict) for d in g for p in d["process_list"])'
    out="$root/${RUN_PREFIX:-train}-$steps-$seed-hip$hip-$mode"
    mkdir "$out"
    if [[ "$mode" == native-aot-real-pullback ]]; then extra+=(--probe-pullback-output "$out/pullback.json"); fi
    if [[ "$mode" == joined-* ]]; then extra+=(--joined-tail-audit "$out/joined-counts.json"); fi
    if [[ "$mode" == padded-gate-* ]]; then extra+=(--probe-layout-table "$out/layout-table.csv"); fi
    profile=()
    if [[ -n "${TRACE_NATIVE_DIR:-}" ]]; then
        profile=(rocprofv3 --kernel-trace --stats --output-format csv --output-directory "$TRACE_NATIVE_DIR/$mode")
        if [[ -n "${TRACE_STEP:-}" ]]; then
            profile+=(--selected-regions --marker-trace)
            extra+=(--probe-roctx --probe-trace-step "$TRACE_STEP")
        fi
        profile+=(--)
    fi
    timeout --kill-after=12s 690s "${profile[@]}" "$py" -m torch.distributed.run --standalone --nproc-per-node=1 --module "$module" \
        --probe-audit "$out/audit.json" --probe-audit-step 1 --probe-cpu-init \
        --data validation-data-16m --out "$out" --benchmark --benchmark-eval --layers 36 --dynamic --deep-only-steps 0 \
        --router-group-rows 8 --compile-projections --compile-head --wave64-swiglu --stream-vocab-head --wave64-query-rope \
        --micro "$micro" --batch-rows 512 --head-chunk "${HEAD_TOKENS:-16384}" --seed "$seed" \
        --steps "$steps" --bench-warmup "$warmup" \
        --deep-rate "${DEEP_RATE:-0.30}" \
        --warm-steps "$warmup" --stable-steps "$stable" --log-every 1 --eval-every 8 --memory-gib "${MEMORY_GIB:-56}" \
        --tuning-table "$tuning" "${ffn[@]}" --aotriton-sequence-output \
        --aotriton-split-library runs/parity-attention-layout-gcd6/liblayout.so --gfx90a-attention wave64-serial-kv \
        --packed-vocab-library runs/parity-vocab-fused-exact/libfused.so "${extra[@]}" > "$out/step.log" 2>&1
    cat "$out/done.json"
done
