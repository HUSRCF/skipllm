#!/bin/bash
set -euo pipefail
ulimit -c 0
cd /media/PM4500/skipllm/diamondhill-perf
py=/home/pc/anaconda3/envs/gemma4-cpu/bin/python
dir=runs/parity-vocab-transpose
hip="$1"
shift
case "$hip" in
    0) smi=(2 3) ;;
    4) smi=(6 7) ;;
    6) smi=(4 5) ;;
    *) exit 2 ;;
esac
export ROCR_VISIBLE_DEVICES="$hip" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export PYTHONPATH="$PWD/code/vocab-transpose:$PWD/code/vocab-layout-scan:$PWD/code/gemm-all-algorithms:$PWD/code/tail-micro-validation:$PWD/code"
mkdir -p "$dir"
for mode in "$@"; do
    amd-smi process -g "${smi[@]}" --json | "$py" -c 'import json,sys; g=json.load(sys.stdin); assert len(g)==2 and not any(isinstance(p["process_info"],dict) for d in g for p in d["process_list"])'
    extra=()
    case "$mode" in
        default|lt)
            module=vocab_transpose_probe
            if [[ "$mode" == lt ]]; then extra=(--backend cublaslt); fi
            ;;
        column-algorithms)
            module=vocab_column_algorithms_probe
            extra=(--library runs/parity-lt-runtime-tuning/libtune.so)
            ;;
        qwen-column-algorithms)
            module=vocab_column_algorithms_probe
            extra=(--library runs/parity-lt-runtime-tuning/libtune.so --qwen --rows 6144 12288 --algorithms 40)
            ;;
        column-pitch) module=vocab_column_pitch_probe ;;
        split-dx) module=vocab_input_gradient_split_probe ;;
        *) exit 2 ;;
    esac
    table=runs/parity-ffn-strides/padded.csv
    if [[ "$mode" == qwen-column-algorithms ]]; then table=runs/parity-qwen-fla-chunks/vocab6144-dx-trial.csv; fi
    timeout --kill-after=12s 160s "$py" -u -m "$module" --table "$table" \
        --out "$dir/$mode-hip$hip.json" "${extra[@]}" >"$dir/$mode-hip$hip.log" 2>&1
done
