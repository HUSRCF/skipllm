#!/bin/bash
set -euo pipefail
ulimit -c 0
cd /media/PM4500/skipllm/diamondhill-perf
out=runs/parity-packed-vocab-ce
src=code/packed-vocab-ce
py=/home/pc/anaconda3/envs/gemma4-cpu/bin/python
mode="${1:-operators}"
hip="${2:-6}"
case "$hip" in
  0) smi=(2 3) ;;
  2) smi=(0 1) ;;
  4) smi=(6 7) ;;
  6) smi=(4 5) ;;
  *) exit 2 ;;
esac
export ROCR_VISIBLE_DEVICES="$hip" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 TORCHINDUCTOR_COMPILE_THREADS=1
export PYTHONPATH="$PWD/$src:$PWD/code/query-rope-native:$PWD/code/query-rope-fusion:$PWD/code/attention-wide-exact:$PWD/code/serial-kv-production:$PWD/code/tail-micro-validation:$PWD/code"
amd-smi process -g "${smi[@]}" --json | python3 -c 'import json,sys; x=json.load(sys.stdin); assert len(x)==2 and not any(isinstance(p["process_info"],dict) for d in x for p in d["process_list"])'
if [[ "$mode" == operators ]]; then
    timeout 90s /opt/rocm/core-10.1/bin/hipcc -std=c++20 --offload-arch=gfx90a -shared -fPIC -O3 \
        -ffp-contract=off -Rpass-analysis=kernel-resource-usage "$src/packed_vocab_ce.hip" \
        -o "$out/libpackedce.so" > "$out/build.log" 2>&1
    timeout --kill-after=12s 210s "$py" -m packed_vocab_ce_probe \
        --library "$out/libpackedce.so" --out "$out/operators.json" > "$out/operators.log" 2>&1
    exit
fi
case "$mode" in
  baseline) entry=(--module ddp_probe) ;;
  packed|online) entry=(--module packed_vocab_ce_probe --packed-vocab-train --row-ce "$mode" --library "$out/libpackedce.so") ;;
  packed-overlap)
    entry=(--module packed_vocab_ce_probe --packed-vocab-train --overlap-vocab --library "$out/libpackedce.so")
    ;;
  exact)
    entry=(--module packed_vocab_ce_probe --packed-vocab-train --row-ce exact
           --library runs/parity-vocab-exact-vector/libvector-triton-exp.so)
    ;;
  *) exit 2 ;;
esac
seed="${3:-379}"
steps="${4:-8}"
case "$steps" in
  8) warm=3; stable=7 ;;
  32) warm=8; stable=28 ;;
  *) exit 2 ;;
esac
run="$out/$mode-$seed-$hip-$steps"
mkdir "$run"
timeout --kill-after=12s 620s "$py" -m torch.distributed.run --standalone --nproc-per-node=1 "${entry[@]}" \
    --probe-audit "$run/audit.json" --probe-audit-step 1 --probe-cpu-init \
    --data validation-data-16m --out "$run" --benchmark --benchmark-eval --layers 36 --dynamic --deep-only-steps 0 \
    --router-group-rows 8 --compile-projections --compile-head --wave64-swiglu --stream-vocab-head --wave64-query-rope \
    --micro 48 --batch-rows 512 --head-chunk 16384 --seed "$seed" \
    --steps "$steps" --bench-warmup "$warm" --warm-steps "$warm" --stable-steps "$stable" --log-every 1 --eval-every 8 --memory-gib 56 \
    --tuning-table runs/parity-large-micro-router-grain/b48-tuning-complete/tuning.csv --aotriton-sequence-output \
    --aotriton-split-library runs/parity-attention-layout-gcd6/liblayout.so --gfx90a-attention wave64-serial-kv \
    > "$run/step.log" 2>&1
test -s "$run/done.json"
