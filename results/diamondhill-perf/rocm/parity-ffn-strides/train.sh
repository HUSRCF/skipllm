#!/bin/bash
set -euo pipefail
ulimit -c 0
cd /media/PM4500/skipllm/diamondhill-perf
py=/home/pc/anaconda3/envs/gemma4-cpu/bin/python
root=runs/parity-ffn-strides
base=runs/parity-large-micro-router-grain/b48-tuning-complete/tuning.csv
hip=$1
seed=$2
shift 2
ranks=1
batch_rows=512
case "$hip" in
    0) smi=(2 3) ;;
    2) smi=(0 1) ;;
    4) smi=(6 7) ;;
    6) smi=(4 5) ;;
    2,4) smi=(0 1 6 7); ranks=2; batch_rows=256 ;;
    *) exit 2 ;;
esac
export ROCR_VISIBLE_DEVICES="$hip" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 TORCHINDUCTOR_COMPILE_THREADS=1
export PYTHONPATH="$PWD/code/ffn-strides:$PWD/code/vocab-mixed-production:$PWD/code/query-rope-native:$PWD/code/query-rope-fusion:$PWD/code/attention-wide-exact:$PWD/code/serial-kv-production:$PWD/code/tail-micro-validation:$PWD/code"
benchmark_path="$PYTHONPATH"

steps=${FFN_STRIDE_STEPS:-8}
audit=${FFN_STRIDE_AUDIT:-1}
case "$steps" in
    8) warmup=3; stable=7 ;;
    32) warmup=8; stable=28 ;;
    *) exit 2 ;;
esac
for mode in "$@"; do
    module=ddp_probe
    table="$base"
    extra=()
    export PYTHONPATH="$benchmark_path"
    case "$mode" in
        baseline*) ;;
        padded)
            module=padded_ffn_probe
            table="$root/padded.csv"
            ;;
        native)
            export PYTHONPATH="$PWD/code/ffn-padded-native:$benchmark_path"
            table="$root/padded.csv"
            extra=(--wave64-padded-ffn)
            ;;
        *) exit 2 ;;
    esac
    amd-smi process -g "${smi[@]}" --json | "$py" -c 'import json,sys; g=json.load(sys.stdin); assert len(g)==int(sys.argv[1]) and not any(isinstance(p["process_info"],dict) for d in g for p in d["process_list"])' "${#smi[@]}"
    out="$root/train-$steps-$mode-$seed-hip$hip"
    mkdir "$out"
    timeout --kill-after=12s 620s "$py" -m torch.distributed.run --standalone --nproc-per-node="$ranks" --module "$module" \
        --probe-audit "$out/audit.json" --probe-audit-step "$audit" --probe-cpu-init \
        --data validation-data-16m --out "$out" --benchmark --benchmark-eval --layers 36 --dynamic --deep-only-steps 0 \
        --router-group-rows 8 --compile-projections --compile-head --wave64-swiglu --stream-vocab-head --wave64-query-rope \
        --micro 48 --batch-rows "$batch_rows" --head-chunk 16384 --seed "$seed" --steps "$steps" --bench-warmup "$warmup" \
        --warm-steps "$warmup" --stable-steps "$stable" --log-every 1 --eval-every 8 --memory-gib 56 \
        --tuning-table "$table" --aotriton-sequence-output \
        --aotriton-split-library runs/parity-attention-layout-gcd6/liblayout.so --gfx90a-attention wave64-serial-kv \
        --packed-vocab-library runs/parity-vocab-fused-exact/libfused.so "${extra[@]}" > "$out/step.log" 2>&1
    cat "$out/done.json"
done
