#!/bin/bash
set -euo pipefail
ulimit -c 0
cd /media/PM4500/skipllm/diamondhill-perf
dir=runs/parity-vocab-partial-retention
src=code/vocab-partial-retention
py=/home/pc/anaconda3/envs/gemma4-cpu/bin/python
hip=${1:-4}
unroll=${2:-2}
case "$hip" in
    0) smi=(2 3) ;;
    4) smi=(6 7) ;;
    *) exit 2 ;;
esac
case "$unroll" in 2|4|8) ;; *) exit 2 ;; esac
suffix=tail
if [[ "$unroll" != 2 ]]; then suffix="tail-unroll$unroll"; fi
mkdir -p "$dir"
export ROCR_VISIBLE_DEVICES="$hip" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export PYTHONPATH="$PWD/$src:$PWD/code/vocab-transpose:$PWD/code/packed-vocab-ce:$PWD/code/tail-micro-validation:$PWD/code"
amd-smi process -g "${smi[@]}" --json | "$py" -c 'import json,sys; g=json.load(sys.stdin); assert len(g)==2 and not any(isinstance(p["process_info"],dict) for d in g for p in d["process_list"])'
timeout 110s /opt/rocm/core-10.1/bin/hipcc -std=c++20 --offload-arch=gfx90a -shared -fPIC -O3 -ffp-contract=off \
    -DFUSED_REREAD_UNROLL="$unroll" -Rpass-analysis=kernel-resource-usage "$src/fused_exact_vocab_ce.hip" \
    -o "$dir/libpartial-$suffix.so" >"$dir/build-$suffix.log" 2>&1
timeout --kill-after=12s 100s "$py" -u -m vocab_partial_retention_probe \
    --library "$dir/libpartial-$suffix.so" --reference runs/parity-vocab-fused-exact/libfused.so \
    --out "$dir/hip$hip-$suffix.json"
