#!/bin/bash
set -euo pipefail
ulimit -c 0
cd /media/PM4500/skipllm/diamondhill-perf
root=runs/parity-dp4-rank-readiness
py=/home/pc/anaconda3/envs/gemma4-cpu/bin/python
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 TORCHINDUCTOR_COMPILE_THREADS=1
export PYTHONPATH="$PWD/code/dp4-rank-readiness:$PWD/code/vocab-mixed-production:$PWD/code/vocab-fused-exact-native:$PWD/code/query-rope-native:$PWD/code/query-rope-fusion:$PWD/code/attention-wide-exact:$PWD/code/serial-kv-production:$PWD/code/tail-micro-validation:$PWD/code"

profile=$1
shift
case "$profile" in
    trace) steps=9 ;;
    timing|ordered) steps=16 ;;
    *) exit 2 ;;
esac

mkdir -p "$root"
for variant in "$@"; do
    launch=()
    trace=()
    extra=()
    monitor=(0 1 4 5)
    samples=(0 1 4 5)
    audit_step=3
    export ROCR_VISIBLE_DEVICES=2,3,6,7
    case "$variant" in
        default-*) ;;
        reversed) export ROCR_VISIBLE_DEVICES=7,6,3,2 ;;
        exclusive) launch=(--numa-binding exclusive) ;;
        packed-*) audit_step=1 ;;
        spread-*)
            export ROCR_VISIBLE_DEVICES=0,2,4,6
            monitor=(0 1 2 3 4 5 6 7)
            samples=(0 2 4 6)
            audit_step=1
            ;;
        *) exit 2 ;;
    esac
    if [[ "$profile" == ordered ]]; then extra+=(--probe-rank-ordered-average); fi
    out="$root/$profile-$variant"
    amd-smi process -g "${monitor[@]}" --json | "$py" -c 'import json,sys; g=json.load(sys.stdin); assert len(g)==int(sys.argv[1]) and not any(isinstance(p["process_info"],dict) for d in g for p in d["process_list"])' "${#monitor[@]}"
    mkdir "$out"
    mkdir "$out/ranks"
    if [[ "$profile" == trace ]]; then
        trace=(rocprofv3 --selected-regions --kernel-trace --marker-trace --rccl-trace --hip-runtime-trace
               --output-format csv --output-directory "$PWD/$out/trace" --)
        extra+=(--probe-roctx --probe-trace-steps 5 6 7)
    fi
    python3 code/dp4-rank-readiness/sample_clocks.py "$out/clocks.jsonl" "${samples[@]}" &
    sampler=$!
    trap 'kill "$sampler" 2>/dev/null || true' EXIT
    timeout --kill-after=12s 240s "${trace[@]}" "$py" -m torch.distributed.run --standalone --nproc-per-node=4 "${launch[@]}" --module ddp_probe \
        --probe-audit "$out/audit.json" --probe-audit-step "$audit_step" --probe-cpu-init --probe-rank-map "$out/ranks" \
        --data validation-data-16m --out "$out" --benchmark --benchmark-eval --layers 36 --dynamic --deep-only-steps 0 \
        --router-group-rows 8 --compile-projections --compile-head --wave64-swiglu --stream-vocab-head --wave64-query-rope \
        --micro 48 --batch-rows 512 --head-chunk 16384 --seed 379 --steps "$steps" --bench-warmup 4 \
        --warm-steps 4 --stable-steps "$((steps - 1))" --log-every 1 --eval-every "$steps" --memory-gib 56 \
        --tuning-table runs/parity-large-micro-router-grain/b48-tuning-complete/tuning.csv --aotriton-sequence-output \
        --aotriton-split-library runs/parity-attention-layout-gcd6/liblayout.so --gfx90a-attention wave64-serial-kv \
        --packed-vocab-library runs/parity-vocab-fused-exact/libfused.so "${extra[@]}" > "$out/step.log" 2>&1
    kill "$sampler" 2>/dev/null || true
    wait "$sampler" || true
    trap - EXIT
    if [[ "$profile" == trace ]]; then
        python3 code/dp4-rank-readiness/ddp_overlap_trace.py "$out/trace" --out "$out/overlap.json" >/dev/null
    fi
    cat "$out/done.json"
done
