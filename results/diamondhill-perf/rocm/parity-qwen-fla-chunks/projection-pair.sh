#!/bin/bash
set -euo pipefail
ulimit -c 0
source_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
cd /media/PM4500/skipllm/diamondhill-perf
hip="$1"
shift
case "$hip" in
    0) smi=(2 3) ;;
    4) smi=(6 7) ;;
    6) smi=(4 5) ;;
    *) exit 2 ;;
esac
py=/home/pc/anaconda3/envs/gemma4-cpu/bin/python
pilot=/media/PM4500/skipllm/qwen35-reader-pilot
root=runs/parity-qwen-fla-chunks
export ROCR_VISIBLE_DEVICES="$hip" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 TORCHINDUCTOR_COMPILE_THREADS=1
export PYTHONPATH="$source_dir:$PWD/code/qwen-screen-6144:$PWD/code/qwen-vocab6144:$PWD/code/qwen-fla-chunks:$PWD/code/gemm-all-algorithms:$PWD/code:$pilot/deps/fla-0.6.0"
export QWEN_PROBE_SPARSE=1 QWEN_PROBE_GUARDED_TEACHER=1 QWEN_PROBE_ROUTE_GROUP_TOKENS=4096
export QWEN_PROBE_SCREEN_TOPK=1 QWEN_PROBE_SCREEN_TOPK_WIDE=1
for mode in "$@"; do
    amd-smi process -g "${smi[@]}" --json | "$py" -c 'import json,sys; g=json.load(sys.stdin); assert len(g)==2 and not any(isinstance(p["process_info"],dict) for d in g for p in d["process_list"])'
    tuning="$root/vocab6144-dx-trial.csv"
    exact="${EXACT_PROJECTION_TABLE:-$root/qwen-projections-hip$hip.csv}"
    case "$mode" in
        scan)
            timeout --kill-after=12s 300s "$py" -u -m vocab_lt_scan --workload qwen-projections \
                --rows 12288 --algorithms "${PROJECTION_ALGORITHMS:-160}" --all-algorithms --base "$tuning" --table "$exact" \
                --library runs/parity-lt-runtime-tuning/libtune.so --out "$root/qwen-projections-hip$hip.json"
            continue
            ;;
        compare)
            timeout --kill-after=12s 120s "$py" -u -m vocab_lt_scan --workload qwen-projections \
                --rows 12288 --base "$root/qwen-projections-hip4.csv" --candidate-table "$exact" \
                --table "$root/qwen-projections-merged-hip$hip.csv" \
                --library runs/parity-lt-runtime-tuning/libtune.so --out "$root/qwen-projections-merge-hip$hip.json"
            continue
            ;;
        mlp)
            timeout --kill-after=12s 160s "$py" -u -m qwen_mlp_pack_probe --rows 12288 \
                --out "$root/qwen-mlp-12288-hip$hip.json"
            continue
            ;;
        reference) ;;
        tuned) tuning="$exact" ;;
        *) exit 2 ;;
    esac
    test -r "$tuning"
    timeout --kill-after=12s 300s "$py" -u -m qwen_fla_retain_train_probe \
        --model /media/PM4500/skipllm/models/Qwen3.5-0.8B --data "$pilot/data-1b-t512" \
        --weights "$pilot/train-1b-pair/model-only/dynamic.pt" \
        --batch "${BATCH_ROWS:-24}" --accumulate "${ACCUMULATE:-1}" \
        --chunk "${VOCAB_CHUNK:-6144}" --warm 8 --steps "${STEPS:-48}" --dev-rows 128 --dev-batch 8 --eager-dev \
        --blas cublaslt --tuning "$tuning" --route-objective teacher-boundary --route-writer-grad \
        --compile-reader --compile-vocab --no-vocab-checkpoint --joint-vocab --fla-conv \
        --compile-writer --compile-teacher --teacher-topk-bf16 --audit-ddp \
        --out "$root/qwen-projections-${RUN_LABEL:-pair}-$mode-hip$hip.json"
done
