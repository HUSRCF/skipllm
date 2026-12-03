#!/bin/bash
set -euo pipefail
ulimit -c 0
cd /media/PM4500/skipllm/diamondhill-perf
root=runs/parity-query-rope-fusion
py=/home/pc/anaconda3/envs/gemma4-cpu/bin/python
library=runs/parity-attention-layout-gcd6/liblayout.so
mode="$1"
name="${2:-$mode}"
seed="${3:-379}"
hip="${4:-6}"
steps="${5:-8}"
case "$hip" in
  0) smi=(2 3) ;;
  2) smi=(0 1) ;;
  4) smi=(6 7) ;;
  6) smi=(4 5) ;;
  *) exit 2 ;;
esac
amd-smi process -g "${smi[@]}" --json | python3 -c 'import json,sys; x=json.load(sys.stdin); assert len(x)==2 and not any(isinstance(p["process_info"],dict) for d in x for p in d["process_list"])'
export ROCR_VISIBLE_DEVICES="$hip" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 TORCHINDUCTOR_COMPILE_THREADS=1
export PYTHONPATH="$PWD/code/query-rope-fusion:$PWD/code/attention-wide-exact:$PWD/code/serial-kv-production:$PWD/code/tail-micro-validation:$PWD/code"
if [[ "$mode" == operator ]]; then
    timeout --signal=TERM --kill-after=12s 180s "$py" -m rope_gradient_probe \
        --probe-rope-library "$library" --probe-rope-operators "$root/$name.json" > "$root/$name.log" 2>&1
    exit
fi
if [[ "$mode" == block* ]]; then
    options=()
    if [[ "$mode" == block-fp32-phase* ]]; then options=(--probe-rope-fp32-phase); fi
    if [[ "$mode" == *first-fma ]]; then options+=(--probe-rope-first-fma); fi
    timeout --signal=TERM --kill-after=12s 180s "$py" -m rope_gradient_probe \
        --probe-rope-library "$library" --probe-rope-block "$root/$name.json" "${options[@]}" > "$root/$name.log" 2>&1
    exit
fi
if [[ "$mode" == swiglu-derivative ]]; then
    timeout --signal=TERM --kill-after=12s 240s "$py" -m swiglu_derivative_gemm_probe \
        --table runs/parity-large-micro-router-grain/b48-tuning-complete/tuning.csv --out "$root/$name.json" \
        > "$root/$name.log" 2>&1
    exit
fi
if [[ "$mode" == layers* ]]; then
    options=()
    if [[ "$mode" == layers-cached-phase ]]; then options=(--probe-rope-cache-phase); fi
    timeout --signal=TERM --kill-after=12s 210s "$py" -m rope_gradient_probe \
        --probe-rope-library "$library" --probe-rope-layer-checksums "$root/$name.json" \
        --probe-rope-table runs/parity-large-micro-router-grain/b48-tuning-complete/tuning.csv \
        --probe-rope-data validation-data-16m "${options[@]}" > "$root/$name.log" 2>&1
    exit
fi
ranks=1
batch_rows=512
case "$mode" in
  base) entry=(--module ddp_probe) ;;
  native-fused)
    export PYTHONPATH="$PWD/code/query-rope-native:$PYTHONPATH"
    entry=(--module ddp_probe --wave64-query-rope)
    ;;
  native-dp2-base|native-dp2-fused)
    export PYTHONPATH="$PWD/code/query-rope-native:$PYTHONPATH"
    export ROCR_VISIBLE_DEVICES="$hip,$((hip + 1))"
    ranks=2
    batch_rows=128
    entry=(--module ddp_probe)
    if [[ "$mode" == native-dp2-fused ]]; then entry+=(--wave64-query-rope); fi
    ;;
  fused) entry=(--module rope_gradient_probe --probe-rope-library "$library") ;;
  fused-fp32-phase) entry=(--module rope_gradient_probe --probe-rope-library "$library" --probe-rope-fp32-phase) ;;
  fused-fp32-phase-first-fma)
    entry=(--module rope_gradient_probe --probe-rope-library "$library" --probe-rope-fp32-phase --probe-rope-first-fma) ;;
  pointwise)
    export TORCHINDUCTOR_MAX_AUTOTUNE_POINTWISE=1
    entry=(--module ddp_probe)
    ;;
  fused-cached-phase)
    entry=(--module rope_gradient_probe --probe-rope-library "$library" --probe-rope-cache-phase)
    ;;
  *) exit 2 ;;
esac
out="$root/$name"
mkdir "$out"
warmup=3
stable=$((steps - 1))
if ((steps == 32)); then
    warmup=8
    stable=28
fi
profile=()
markers=()
if [[ -n "${ROPE_TRACE_UPDATE:-}" ]]; then
    profile=(rocprofv3 --selected-regions --kernel-trace --hip-runtime-trace --marker-trace --output-format csv
             --output-directory "$PWD/$out/trace" --)
    markers=(--probe-roctx --probe-trace-step "$ROPE_TRACE_UPDATE")
fi
timeout --signal=TERM --kill-after=12s 620s "${profile[@]}" "$py" -m torch.distributed.run --standalone --nproc-per-node="$ranks" "${entry[@]}" \
    --probe-audit "$out/audit.json" --probe-audit-step "${ROPE_AUDIT_STEP:-1}" --probe-cpu-init \
    "${markers[@]}" \
    --data validation-data-16m --out "$out" --benchmark --benchmark-eval --seed "$seed" --layers 36 --dynamic --deep-only-steps 0 \
    --router-group-rows 8 --compile-projections --compile-head --wave64-swiglu --stream-vocab-head --micro 48 --batch-rows "$batch_rows" \
    --head-chunk 16384 --steps "$steps" --bench-warmup "$warmup" --warm-steps "$warmup" --stable-steps "$stable" \
    --log-every 4 --eval-every 8 --memory-gib 56 --tuning-table runs/parity-large-micro-router-grain/b48-tuning-complete/tuning.csv \
    --gfx90a-attention wave64-serial-kv --aotriton-sequence-output --aotriton-split-library "$library" > "$out/step.log" 2>&1
cat "$out/done.json"
