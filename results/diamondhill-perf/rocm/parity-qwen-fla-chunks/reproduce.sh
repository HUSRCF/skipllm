#!/bin/bash
set -euo pipefail
ulimit -c 0
cd /media/PM4500/skipllm/diamondhill-perf
py=/home/pc/anaconda3/envs/gemma4-cpu/bin/python
root=runs/parity-qwen-fla-chunks
pilot=/media/PM4500/skipllm/qwen35-reader-pilot
weights="$pilot/pilot-mi250-fla-7h/model-only-36864/dynamic.pt"
data="$pilot/data"
if [[ "${FULL_ENDPOINT:-0}" == 1 ]]; then
    weights="$pilot/train-1b-pair/model-only/dynamic.pt"
    data="$pilot/data-1b-t512"
fi
hip="$1"
mode="$2"
case "$hip" in
    0) smi=(2 3) ;;
    2) smi=(0 1) ;;
    4) smi=(6 7) ;;
    6) smi=(4 5) ;;
    *) exit 2 ;;
esac
export ROCR_VISIBLE_DEVICES="$hip" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 TORCHINDUCTOR_COMPILE_THREADS=1
export PYTHONPATH="${QWEN_PROBE_CODE:-$PWD/code/qwen-fla-chunks}:$PWD/code:$pilot/deps/fla-0.6.0"
amd-smi process -g "${smi[@]}" --json | "$py" -c 'import json,sys; g=json.load(sys.stdin); assert len(g)==2 and not any(isinstance(p["process_info"],dict) for d in g for p in d["process_list"])'
mkdir -p "$root"
case "$mode" in
    profile|control*|bf16-topk*|sparse-train*|retain-train*)
        extra=()
        module=native_reader_qwen35_pilot_speed
        if [[ "$mode" == profile || "${PROFILE_UPDATE:-0}" == 1 ]]; then extra=(--profile); fi
        if [[ "$mode" != profile ]]; then extra+=(--audit-ddp); fi
        if [[ "$mode" == bf16-topk* || "$mode" == sparse-train* || "$mode" == retain-train* ]]; then
            extra+=(--teacher-topk-bf16)
        fi
        if [[ "$mode" == sparse-train* ]]; then module=qwen_sparse_kl_train_probe; extra+=(--parity); fi
        if [[ "$mode" == retain-train* ]]; then module=qwen_fla_retain_train_probe; fi
        if [[ "$mode" == retain-train* && "${PROBE_PARITY:-0}" == 1 ]]; then extra+=(--parity); fi
        if [[ "$mode" == retain-train-sparse* ]]; then export QWEN_PROBE_SPARSE=1; fi
        if [[ "$mode" == retain-train-sparse-joint-tail || "$mode" == retain-train-sparse-combined ]]; then
            export QWEN_PROBE_JOINT_TAIL=1
        fi
        if [[ "$mode" == retain-train-sparse-guarded-teacher || "$mode" == retain-train-sparse-combined ]]; then
            export QWEN_PROBE_GUARDED_TEACHER=1
        fi
        if [[ "$mode" == retain-train-sparse-overlap-teacher ]]; then export QWEN_PROBE_OVERLAP_TEACHER=1; fi
        if [[ "$mode" == retain-train-sparse-overlap-targets ]]; then export QWEN_PROBE_OVERLAP_TEACHER=targets; fi
        if [[ "$mode" == retain-train-sparse-overlap-guarded ]]; then
            export QWEN_PROBE_GUARDED_TEACHER=1 QWEN_PROBE_OVERLAP_TEACHER=deferred-targets
        fi
        if [[ -n "${DEV_BATCH:-}" ]]; then extra+=(--dev-batch "$DEV_BATCH"); fi
        if [[ "${EAGER_DEV:-0}" == 1 ]]; then extra+=(--eager-dev); fi
        if [[ -n "${PARITY_MICROBATCH:-}" ]]; then extra+=(--parity-microbatch "$PARITY_MICROBATCH"); fi
        if [[ -n "${QWEN_TUNING_TABLE:-}" ]]; then
            test -s "$QWEN_TUNING_TABLE"
            extra+=(--tuning "$QWEN_TUNING_TABLE")
        fi
        timeout --kill-after=12s 420s "$py" -m "$module" \
            --model /media/PM4500/skipllm/models/Qwen3.5-0.8B --data "$data" --weights "$weights" \
            --batch "${MICRO_BATCH:-8}" --accumulate "${ACCUMULATE:-1}" --chunk "${TOKEN_CHUNK:-4096}" --warm 8 \
            --steps "${STEPS:-32}" --dev-rows "${DEV_ROWS:-0}" \
            --blas cublaslt --route-objective teacher-boundary --route-writer-grad \
            --compile-reader --compile-vocab --no-vocab-checkpoint --joint-vocab \
            --fla-conv --compile-writer --compile-teacher "${extra[@]}" --out "$root/${REPORT_NAME:-$mode}-hip$hip.json"
        ;;
    operators)
        timeout --kill-after=12s 480s "$py" -m qwen_fla_chunk_probe --out "$root/operators-hip$hip.json"
        ;;
    retain-fla)
        timeout --kill-after=12s 240s "$py" -m qwen_fla_retain_probe --out "$root/retain-fla-hip$hip.json"
        ;;
    fla-schedule)
        timeout --kill-after=12s 420s "$py" -m qwen_fla_schedule_probe --batch "${FLA_BATCH:-8}" \
            --out "$root/${REPORT_NAME:-fla-schedule}-hip$hip.json"
        ;;
    teacher-topk)
        timeout --kill-after=12s 360s "$py" -m qwen_teacher_topk_probe \
            --model /media/PM4500/skipllm/models/Qwen3.5-0.8B --data "$pilot/data" --out "$root/teacher-topk-hip$hip.json"
        ;;
    guarded-topk)
        timeout --kill-after=12s 360s "$py" -m qwen_teacher_topk_probe --guarded-normalization \
            --model /media/PM4500/skipllm/models/Qwen3.5-0.8B --data "$data" --out "$root/guarded-topk-hip$hip.json"
        ;;
    sparse-kl)
        timeout --kill-after=12s 360s "$py" -m qwen_sparse_kl_backward_probe --out "$root/sparse-kl-hip$hip.json"
        ;;
    sparse-kl-wide)
        timeout --kill-after=12s 360s "$py" -m qwen_sparse_kl_backward_probe --rows "${VOCAB_ROWS:-16384}" \
            --out "$root/${REPORT_NAME:-sparse-kl-wide}-hip$hip.json"
        ;;
    *) exit 2 ;;
esac
