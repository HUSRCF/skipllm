#!/bin/bash
set -euo pipefail
ulimit -c 0
cd /media/PM4500/skipllm/diamondhill-perf
py=/home/pc/anaconda3/envs/gemma4-cpu/bin/python
root=runs/parity-ffn-update-pack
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
export PYTHONPATH="$PWD/code/ffn-update-pack:$PWD/code/ffn-padded-native:$PWD/code/vocab-mixed-production:$PWD/code/query-rope-native:$PWD/code/query-rope-fusion:$PWD/code/attention-wide-exact:$PWD/code/serial-kv-production:$PWD/code/tail-micro-validation:$PWD/code"
benchmark_path="$PYTHONPATH"
steps=${STEPS:-8}
warmup=${WARMUP:-3}
warm_steps=${WARM_STEPS:-3}
stable_steps=${STABLE_STEPS:-$((steps - 1))}
eval_every=${EVAL_EVERY:-$steps}
mkdir -p "$root"
for variant in "$@"; do
    module=ddp_probe
    extra=()
    export PYTHONPATH="$benchmark_path"
    export STAGE_ALL_PROJECTIONS=0
    case "$variant" in
        control*) ;;
        native*)
            export PYTHONPATH="$PWD/code/ffn-stage-native:$PYTHONPATH"
            extra=(--wave64-stage-ffn-weights)
            ;;
        staged-all*) module=ffn_update_pack_probe; export STAGE_ALL_PROJECTIONS=1 ;;
        staged*) module=ffn_update_pack_probe ;;
        *) exit 2 ;;
    esac
    amd-smi process -g "${smi[@]}" --json | "$py" -c 'import json,sys; g=json.load(sys.stdin); assert len(g)==2 and not any(isinstance(p["process_info"],dict) for d in g for p in d["process_list"])'
    out="$root/${RUN_PREFIX:-update}-$steps-$seed-hip$hip-$variant"
    mkdir "$out"
    timeout --kill-after=12s 650s "$py" -m torch.distributed.run --standalone --nproc-per-node=1 --module "$module" \
        --probe-audit "$out/audit.json" --probe-audit-step 1 --probe-cpu-init \
        --data validation-data-16m --out "$out" --benchmark --benchmark-eval --layers 36 --dynamic --deep-only-steps 0 \
        --router-group-rows 8 --compile-projections --compile-head --wave64-swiglu --stream-vocab-head --wave64-query-rope \
        --micro 48 --batch-rows 512 --head-chunk 16384 --seed "$seed" --steps "$steps" --bench-warmup "$warmup" \
        --warm-steps "$warm_steps" --stable-steps "$stable_steps" --log-every 1 --eval-every "$eval_every" --memory-gib 56 \
        --tuning-table runs/parity-ffn-strides/padded.csv --wave64-padded-ffn --aotriton-sequence-output \
        --aotriton-split-library runs/parity-attention-layout-gcd6/liblayout.so --gfx90a-attention wave64-serial-kv \
        --packed-vocab-library runs/parity-vocab-fused-exact/libfused.so "${extra[@]}" > "$out/step.log" 2>&1
    cat "$out/done.json"
done
