#!/bin/bash
set -euo pipefail
ulimit -c 0
cd /media/PM4500/skipllm/diamondhill-perf
root=runs/parity-vocab-layout-scan
py=/home/pc/anaconda3/envs/gemma4-cpu/bin/python
hip="$1"
seed="$2"
shift 2
case "$hip" in
    0) smi=(2 3) ;;
    2) smi=(0 1) ;;
    4) smi=(6 7) ;;
    6) smi=(4 5) ;;
    *) exit 2 ;;
esac
export ROCR_VISIBLE_DEVICES="$hip" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 TORCHINDUCTOR_COMPILE_THREADS=1
export PYTHONPATH="$PWD/code/vocab-layout-scan:$PWD/code/vocab-fused-exact-native:$PWD/code/query-rope-native:$PWD/code/query-rope-fusion:$PWD/code/attention-wide-exact:$PWD/code/serial-kv-production:$PWD/code/tail-micro-validation:$PWD/code"
for mode in "$@"; do
    flags=()
    case "$mode" in
        baseline) ;;
        projection32) flags=(--probe-projection-rows 32768 --probe-keep-weight-order) ;;
        forward48) flags=(--probe-projection-rows 49152 --probe-keep-input-order --probe-keep-weight-order) ;;
        all32) flags=(--probe-projection-rows 32768) ;;
        all48) flags=(--probe-projection-rows 49152) ;;
        accumulation-mixed) flags=(--probe-accumulation mixed) ;;
        accumulation-fused) flags=(--probe-accumulation triton) ;;
        *) exit 2 ;;
    esac
    amd-smi process -g "${smi[@]}" --json | "$py" -c 'import json,sys;x=json.load(sys.stdin);assert len(x)==2 and not any(isinstance(p["process_info"],dict) for d in x for p in d["process_list"])'
    out="$root/train-$mode-$seed-hip$hip"
    mkdir "$out"
    timeout --kill-after=12s 240s "$py" -m torch.distributed.run --standalone --nproc-per-node=1 --module wide_vocab_training_probe \
        --probe-audit "$out/audit.json" --probe-audit-step 1 --probe-cpu-init \
        --data validation-data-16m --out "$out" --benchmark --benchmark-eval --layers 36 --dynamic --deep-only-steps 0 \
        --router-group-rows 8 --compile-projections --compile-head --wave64-swiglu --stream-vocab-head --wave64-query-rope \
        --micro 48 --batch-rows 512 --head-chunk 16384 --seed "$seed" --steps 8 --bench-warmup 3 \
        --warm-steps 3 --stable-steps 7 --log-every 1 --eval-every 8 --memory-gib 56 \
        --tuning-table runs/parity-large-micro-router-grain/b48-tuning-complete/tuning.csv --aotriton-sequence-output \
        --aotriton-split-library runs/parity-attention-layout-gcd6/liblayout.so --gfx90a-attention wave64-serial-kv \
        --packed-vocab-library runs/parity-vocab-fused-exact/libfused.so "${flags[@]}" > "$out/step.log" 2>&1
    cat "$out/done.json"
done
