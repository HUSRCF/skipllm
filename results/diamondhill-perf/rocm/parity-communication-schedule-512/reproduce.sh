#!/bin/bash
set -euo pipefail
cd /media/PM4500/skipllm/diamondhill-perf
amd-smi process --json | python3 -c 'import json,sys;x=json.load(sys.stdin);assert len(x)==8 and not any(isinstance(p,dict) and isinstance(p.get("process_info"),dict) for v in x for p in v["process_list"])'
export ROCR_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 TORCHINDUCTOR_COMPILE_THREADS=1 HSA_NO_SCRATCH_RECLAIM=1
export PYTHONPATH="$PWD/code/communication-schedule:$PWD/code/tail-micro-validation:$PWD/code"
python_run=/home/pc/anaconda3/envs/gemma4-cpu/bin/python
name="$1"
shift
out="runs/parity-communication-schedule-512/$name"
if [[ -f "$out/curve.jsonl" ]]; then
  echo "Choose a new run name to keep the training curves separate" >&2
  exit 1
fi
mkdir -p "$out"
profile=()
marks=()
launcher=()
if [[ -n "${DIAMONDHILL_NUMA_BINDING:-}" ]]; then
  launcher=(--numa-binding "$DIAMONDHILL_NUMA_BINDING")
fi
if [[ "$name" == trace-* ]]; then
  profile=(rocprofv3 --selected-regions --kernel-trace --marker-trace --hip-runtime-trace --rccl-trace --output-format csv --output-directory "$PWD/$out/trace" --)
  marks=(--probe-roctx --probe-trace-step 8)
fi
timeout --signal=TERM --kill-after=12s 180s "${profile[@]}" "$python_run" -m torch.distributed.run --standalone --nproc-per-node=8 "${launcher[@]}" code/communication-schedule/ddp_probe.py \
  --probe-audit "$out/audit.json" --probe-audit-step 2 --probe-cpu-init --data validation-data-16m --out "$out" \
  --benchmark --layers 36 --dynamic --deep-only-steps 0 --router-group-rows 8 --compile-projections --compile-head --wave64-swiglu \
  --micro 16 --batch-rows 512 --head-chunk 16384 --steps 20 --bench-warmup 5 --warm-steps 5 --stable-steps 17 --log-every 2 \
  --memory-gib 55 --tuning-table runs/parity-vocab-lt-scan-gcd2/tuning.csv \
  --aotriton-sequence-output --aotriton-split-library runs/parity-attention-layout-gcd6/liblayout.so "${marks[@]}" "$@" > "$out/step.log" 2>&1
cat "$out/done.json"
