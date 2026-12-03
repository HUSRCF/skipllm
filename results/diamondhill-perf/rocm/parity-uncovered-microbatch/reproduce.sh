#!/bin/bash
set -euo pipefail
ulimit -c 0
cd /media/PM4500/skipllm/diamondhill-perf
root=runs/parity-uncovered-microbatch
py=/home/pc/anaconda3/envs/gemma4-cpu/bin/python
base=runs/parity-large-micro-router-grain/b48-tuning-complete/tuning.csv
case "${MICRO_HIP:-0}" in
    0) smi=(2 3) ;;
    4) smi=(6 7) ;;
    *) exit 2 ;;
esac
export ROCR_VISIBLE_DEVICES="${MICRO_HIP:-0}" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 TORCHINDUCTOR_COMPILE_THREADS=1
export PYTHONPATH="$PWD/code/microbatch40:$PWD/code/query-rope-fusion:$PWD/code/attention-wide-exact:$PWD/code/shared-attention-scores:$PWD/code/tail-micro-validation:$PWD/code"
amd-smi process -g "${smi[@]}" --json | python3 -c 'import json,sys; x=json.load(sys.stdin); assert len(x)==2 and not any(isinstance(p["process_info"],dict) for d in x for p in d["process_list"])'
case "$1" in
    attention)
        timeout --signal=TERM --kill-after=12s 120s "$py" - > "$root/attention40.json" <<'PY'
import json
from pathlib import Path

import torch

from gemm_probe import time_operator
from native_reader_aotriton import load_library, setup_forward, split_backward
from native_reader_wave64_attention import packed_backward
from shared_scores_attention_probe import build_tensors

torch.manual_seed(379)
lib = load_library(Path("runs/parity-attention-layout-gcd6/liblayout.so"))
setup_forward(lib)
q, k, v, dy, y, lse = build_tensors(lib, 40)

def reference():
    return split_backward(lib, q, k, v, y, dy, lse, .125)

def candidate():
    return packed_backward(q, k, v, y, dy, lse, serial_kv=True)

same = [torch.equal(a.view(torch.int16), b.view(torch.int16)) for a, b in zip(reference(), candidate(), strict=True)]
print(json.dumps(dict(batch=40, bitwise=same, aotriton_us=time_operator(reference), wave64_us=time_operator(candidate))))
assert all(same)
PY
        exit ;;
    tune)
        test ! -e "$root/b40.csv"
        timeout --signal=TERM --kill-after=12s 360s "$py" -m gemm_probe --workload web --web-tokens 40960 \
            --base-table "$base" --tuning "$root/b40.csv" --out "$root/gemm40.json" > "$root/gemm40.log" 2>&1
        exit ;;
    tune-dw)
        timeout --signal=TERM --kill-after=12s 170s "$py" -m gemm_probe --workload web --web-tokens 40960 --directions dw \
            --base-table "$root/b40.csv" --tuning "$root/b40-complete.csv" --out "$root/gemm40-dw.json" \
            > "$root/gemm40-dw.log" 2>&1
        exit ;;
    40) table="$root/b40.csv"; micro=40
        if [[ -f "$root/b40-complete.csv" ]]; then table="$root/b40-complete.csv"; fi ;;
    48) table="$base"; micro=48 ;;
    *) exit 2 ;;
esac
out="$root/b$micro"
mkdir "$out"
timeout --signal=TERM --kill-after=12s 400s "$py" -m torch.distributed.run --standalone --nproc-per-node=1 \
    --module ddp_probe --probe-audit "$out/audit.json" --probe-audit-step 1 --probe-cpu-init \
    --data validation-data-16m --out "$out" --benchmark --benchmark-eval --seed 379 --layers 36 --dynamic --deep-only-steps 0 \
    --router-group-rows 8 --compile-projections --compile-head --wave64-swiglu --stream-vocab-head --micro "$micro" \
    --batch-rows 512 --head-chunk 16384 --steps 8 --bench-warmup 3 --warm-steps 3 --stable-steps 7 \
    --log-every 4 --eval-every 8 --memory-gib 56 --tuning-table "$table" --gfx90a-attention wave64-serial-kv \
    --aotriton-sequence-output --aotriton-split-library runs/parity-attention-layout-gcd6/liblayout.so > "$out/step.log" 2>&1
cat "$out/done.json"
