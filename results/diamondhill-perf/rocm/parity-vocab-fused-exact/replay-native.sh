#!/bin/bash
set -euo pipefail
ulimit -c 0
cd /media/PM4500/skipllm/diamondhill-perf
out=runs/parity-vocab-fused-exact
py=/home/pc/anaconda3/envs/gemma4-cpu/bin/python
mode="$1"
ranks="${2:-1}"
hip="${3:-6}"
case "$hip" in
  0) smi=(2 3) ;;
  2) smi=(0 1) ;;
  4) smi=(6 7) ;;
  6) smi=(4 5) ;;
  *) exit 2 ;;
esac
case "$ranks" in
  1)
    devices="$hip"; rows=512; steps="${4:-8}"
    case "$steps" in
      8) warm=3; stable=7 ;;
      32) warm=8; stable=28 ;;
      *) exit 2 ;;
    esac
    ;;
  2) devices="$hip,$((hip + 1))"; rows=128; steps=4; warm=1; stable=3 ;;
  *) exit 2 ;;
esac
flags=()
case "$mode" in
  baseline) ;;
  native) flags=(--packed-vocab-library "$out/libfused.so") ;;
  *) exit 2 ;;
esac
export ROCR_VISIBLE_DEVICES="$devices" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 TORCHINDUCTOR_COMPILE_THREADS=1
export PYTHONPATH="$PWD/code/vocab-fused-exact-native:$PWD/code/query-rope-native:$PWD/code/query-rope-fusion:$PWD/code/attention-wide-exact:$PWD/code/serial-kv-production:$PWD/code/tail-micro-validation:$PWD/code"
amd-smi process -g "${smi[@]}" --json | python3 -c 'import json,sys;x=json.load(sys.stdin);assert len(x)==2 and not any(isinstance(p["process_info"],dict) for d in x for p in d["process_list"])'
seed="${5:-379}"
run="$out/$mode-dp$ranks-hip$hip"
if (( steps == 32 )); then
    run="$run-$seed-$steps"
fi
mkdir "$run"
timeout --kill-after=12s 620s "$py" -m torch.distributed.run --standalone --nproc-per-node="$ranks" --module ddp_probe \
    --probe-audit "$run/audit.json" --probe-audit-step 1 --probe-cpu-init \
    --data validation-data-16m --out "$run" --benchmark --benchmark-eval --layers 36 --dynamic --deep-only-steps 0 \
    --router-group-rows 8 --compile-projections --compile-head --wave64-swiglu --stream-vocab-head --wave64-query-rope \
    --micro 48 --batch-rows "$rows" --head-chunk 16384 --seed "$seed" --steps "$steps" --bench-warmup "$warm" \
    --warm-steps "$warm" --stable-steps "$stable" --log-every 1 --eval-every 8 --memory-gib 56 \
    --tuning-table runs/parity-large-micro-router-grain/b48-tuning-complete/tuning.csv --aotriton-sequence-output \
    --aotriton-split-library runs/parity-attention-layout-gcd6/liblayout.so --gfx90a-attention wave64-serial-kv \
    "${flags[@]}" > "$run/step.log" 2>&1
test -s "$run/done.json"
