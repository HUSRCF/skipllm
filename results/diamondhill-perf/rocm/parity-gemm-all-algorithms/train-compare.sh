#!/bin/bash
set -euo pipefail
cd /media/PM4500/skipllm/diamondhill-perf
for ((tick=0; tick<40; tick++)); do
  [[ -s runs/parity-attention-factorial-211/ck-forward/done.json ]] && break
  sleep 3
done
test -s runs/parity-attention-factorial-211/ck-forward/done.json
sleep 3
export ROCR_VISIBLE_DEVICES=0 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 TORCHINDUCTOR_COMPILE_THREADS=1
export PYTHONPATH="$PWD/code/attention-production:$PWD/code/tail-micro-validation:$PWD/code"
py=/home/pc/anaconda3/envs/gemma4-cpu/bin/python
run() {
  local name="$1" table="$2"
  amd-smi process -g 2 3 --json | python3 -c 'import json,sys;x=json.load(sys.stdin);assert len(x)==2 and not any(isinstance(p,dict) and isinstance(p.get("process_info"),dict) for v in x for p in v["process_list"])'
  local out="runs/parity-gemm-all-algorithms/$name"
  mkdir "$out"
  timeout --signal=TERM --kill-after=12s 230s "$py" -m torch.distributed.run --standalone --nproc-per-node=1 \
    --module streamed_vocab_probe --stream-vocab-joint --probe-audit "$out/audit.json" --probe-audit-step 1 --probe-cpu-init \
    --data validation-data-16m --out "$out" --benchmark --benchmark-eval --layers 36 --dynamic --deep-only-steps 0 \
    --router-group-rows 8 --compile-projections --compile-head --wave64-swiglu --micro 48 --batch-rows 512 --head-chunk 16384 \
    --steps 6 --bench-warmup 3 --warm-steps 3 --stable-steps 5 --log-every 1 --eval-every 6 --memory-gib 56 \
    --tuning-table "$table" --aotriton-sequence-output \
    --aotriton-split-library runs/parity-attention-layout-gcd6/liblayout.so > "$out/step.log" 2>&1
  cat "$out/done.json"
}
run train-reference runs/parity-large-micro-router-grain/b48-tuning-complete/tuning.csv
run train-vocabulary runs/parity-gemm-all-algorithms/vocabulary.csv
