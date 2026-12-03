#!/bin/bash
set -euo pipefail
ulimit -c 0
cd /media/PM4500/skipllm/diamondhill-perf
py=/home/pc/anaconda3/envs/gemma4-cpu/bin/python
root=runs/parity-qwen-fla-chunks
pilot=/media/PM4500/skipllm/qwen35-reader-pilot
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
export PYTHONPATH="$PWD/code/qwen-screen-6144:$PWD/code/qwen-vocab6144:$PWD/code/qwen-fla-chunks:$PWD/code:$pilot/deps/fla-0.6.0"
export QWEN_PROBE_SPARSE=1 QWEN_PROBE_GUARDED_TEACHER=1 QWEN_PROBE_ROUTE_GROUP_TOKENS=4096
for mode in "$@"; do
    amd-smi process -g "${smi[@]}" --json | "$py" -c 'import json,sys; g=json.load(sys.stdin); assert len(g)==2 and not any(isinstance(p["process_info"],dict) for d in g for p in d["process_list"])'
    extra=()
    export QWEN_PROBE_SCREEN_TOPK=1 QWEN_PROBE_SCREEN_TOPK_WIDE=0
    case "$mode" in
        topk6144|topk8192)
            rows=${mode#topk}
            timeout --kill-after=12s 240s "$py" -u -m qwen_teacher_sparse_topk_probe \
                --model /media/PM4500/skipllm/models/Qwen3.5-0.8B --data "$pilot/data-1b-t512" \
                --batch "$((rows / 512))" --strict-order --out "$root/teacher-screened-$rows-hip$hip.json"
            continue
            ;;
        narrow) chunk=4096 ;;
        wider)
            chunk=8192
            export QWEN_PROBE_SCREEN_TOPK_WIDE=1
            ;;
        wide|wide-control)
            chunk=6144
            extra=(--tuning "$root/vocab6144-dx-trial.csv")
            export QWEN_PROBE_SCREEN_TOPK_WIDE=1
            if [[ "$mode" == wide-control ]]; then export QWEN_PROBE_SCREEN_TOPK=0; fi
            ;;
        *) exit 2 ;;
    esac
    timeout --kill-after=12s 300s "$py" -u -m qwen_fla_retain_train_probe \
        --model /media/PM4500/skipllm/models/Qwen3.5-0.8B --data "$pilot/data-1b-t512" \
        --weights "$pilot/train-1b-pair/model-only/dynamic.pt" --batch 24 --accumulate 1 \
        --chunk "$chunk" --warm 8 --steps "${STEPS:-48}" --dev-rows 128 --dev-batch 8 --eager-dev \
        --blas cublaslt --route-objective teacher-boundary --route-writer-grad \
        --compile-reader --compile-vocab --no-vocab-checkpoint --joint-vocab --fla-conv \
        --compile-writer --compile-teacher --teacher-topk-bf16 --audit-ddp "${extra[@]}" \
        --out "$root/batch24-screen-width-$mode-hip$hip.json"
done
