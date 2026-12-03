#!/bin/bash
set -euo pipefail
ulimit -c 0
cd /media/PM4500/skipllm/diamondhill-perf
root=runs/parity-kv-prefetch
py=/home/pc/anaconda3/envs/gemma4-cpu/bin/python
case "$1" in
    0) smi=(2 3) ;;
    2) smi=(0 1) ;;
    4) smi=(6 7) ;;
    6) smi=(4 5) ;;
    *) exit 2 ;;
esac
amd-smi process -g "${smi[@]}" --json | "$py" -c 'import json,sys;x=json.load(sys.stdin);assert len(x)==2 and not any(isinstance(p["process_info"],dict) for d in x for p in d["process_list"])'
export ROCR_VISIBLE_DEVICES="$1" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 TORCHINDUCTOR_COMPILE_THREADS=1
export PYTHONPATH="$PWD/code/kv-prefetch:$PWD/code/query-rope-native:$PWD/code/attention-wide-exact:$PWD/code/serial-kv-production:$PWD/code/shared-attention-scores:$PWD/code/tail-micro-validation:$PWD/code"
mode="${3:-prefetch}"
mode_flags=()
case "$mode" in
    prefetch) module=attention_kv_prefetch_probe; out="$root/b$2-hip$1" ;;
    gluon) module=attention_gluon_kv_probe; out="$root/gluon-b$2-hip$1" ;;
    llvm) module=attention_llvm_schedule_probe; out="$root/llvm-b$2-hip$1" ;;
    pipeline|pipeline-async)
        module=attention_llvm_schedule_probe
        out="$root/$mode-b$2-hip$1"
        mode_flags=(--pipeline)
        export TRITON_HIP_USE_ASYNC_COPY=0
        if [[ "$mode" == pipeline-async ]]; then
            export TRITON_HIP_USE_ASYNC_COPY=1
        fi
        ;;
    gluon-direct|gluon-buffer)
        module=attention_gluon_kv_probe
        out="$root/$mode-b$2-hip$1"
        mode_flags=(--mode "${mode#gluon-}")
        ;;
    *) exit 2 ;;
esac
out="$out${4:+-$4}"
mkdir "$out"
timeout --kill-after=12s 360s "$py" -m "$module" \
    --library runs/parity-attention-layout-gcd6/liblayout.so --batch "$2" \
    --out "$out/operators.json" "${mode_flags[@]}" > "$out/operators.log" 2>&1
