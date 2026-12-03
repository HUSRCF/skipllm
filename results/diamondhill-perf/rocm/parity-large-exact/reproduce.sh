#!/bin/bash
set -euo pipefail
ulimit -c 0
cd /media/PM4500/skipllm/diamondhill-perf
choice="$1"
out=runs/parity-large-exact
case "$choice" in
  operators|b48|b56|b56-reference|b56-h16) hip=0; smi=(2 3) ;;
  b64|b64-reference|b64-entry) hip=2; smi=(0 1) ;;
  *) exit 2 ;;
esac
amd-smi process -g "${smi[@]}" --json | python3 -c 'import json,sys; x=json.load(sys.stdin); assert len(x)==2 and not any(isinstance(p["process_info"],dict) for d in x for p in d["process_list"])'
export ROCR_VISIBLE_DEVICES="$hip" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 TORCHINDUCTOR_COMPILE_THREADS=1
export PYTHONPATH="$PWD/code/attention-wide-exact:$PWD/code/serial-kv-production:$PWD/code/aotriton-schedule:$PWD/code/tail-micro-validation:$PWD/code"
py=/home/pc/anaconda3/envs/gemma4-cpu/bin/python
lib=runs/parity-attention-layout-gcd6/liblayout.so
base=runs/parity-large-micro-router-grain/b48-tuning-complete/tuning.csv
if [[ "$choice" == operators ]]; then
  timeout --signal=TERM --kill-after=10s 150s "$py" -m aotriton_dense_packing_probe \
    --source code/upstream-aotriton-0112/tritonsrc --library "$lib" --out "$out/operators.json" \
    --integrated --batches 56 64 > "$out/operators.log" 2>&1
  cat "$out/operators.json"
  exit
fi
dir="$out/$choice"
mkdir "$dir"
case "$choice" in
  b48) micro=48; table="$base"; limit=56 ;;
  b56|b56-reference|b56-h16) micro=56; table=runs/parity-attention-two-seeds/projection-lt-micro56/tuning.csv; limit=58 ;;
  b64|b64-reference|b64-entry) micro=64; table="$base"; limit=61.5 ;;
esac
attention=(--gfx90a-attention wave64-serial-kv)
if [[ "$choice" == *-reference ]]; then attention=(); fi
chunk=8192
if [[ "$choice" == b56-h16 ]]; then chunk=16384; fi
if [[ "$micro" == 64 ]]; then export PYTORCH_ALLOC_CONF=expandable_segments:True; fi
module=(--module streamed_vocab_probe --stream-vocab-joint)
if [[ "$choice" == b64-entry ]]; then module=(--module ddp_probe --stream-vocab-head); fi
timeout --signal=TERM --kill-after=12s 310s "$py" -m torch.distributed.run --standalone --nproc-per-node=1 \
  "${module[@]}" --probe-audit "$dir/audit.json" --probe-audit-step 1 --probe-cpu-init \
  --data validation-data-16m --out "$dir" --benchmark --benchmark-eval --seed 379 --layers 36 --dynamic --deep-only-steps 0 \
  --router-group-rows 8 --compile-projections --compile-head --wave64-swiglu --micro "$micro" --batch-rows 512 --head-chunk "$chunk" \
  --steps 8 --bench-warmup 3 --warm-steps 3 --stable-steps 7 --log-every 1 --eval-every 4 --memory-gib "$limit" \
  --tuning-table "$table" --aotriton-sequence-output --aotriton-split-library "$lib" "${attention[@]}" > "$dir/step.log" 2>&1
cat "$dir/done.json"
