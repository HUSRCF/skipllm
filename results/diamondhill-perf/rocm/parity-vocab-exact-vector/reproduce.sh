#!/bin/bash
set -euo pipefail
ulimit -c 0
cd /media/PM4500/skipllm/diamondhill-perf
out=runs/parity-vocab-exact-vector
src=code/vocab-exact-vector
py=/home/pc/anaconda3/envs/gemma4-cpu/bin/python
mode="${1:-system}"
export ROCR_VISIBLE_DEVICES=0 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 TORCHINDUCTOR_COMPILE_THREADS=1
export PYTHONPATH="$PWD/$src:$PWD/code/packed-vocab-ce:$PWD/code/query-rope-native:$PWD/code/attention-wide-exact:$PWD/code/tail-micro-validation:$PWD/code"
amd-smi process -g 2 3 --json | python3 -c 'import json,sys;x=json.load(sys.stdin);assert len(x)==2 and not any(isinstance(p["process_info"],dict) for d in x for p in d["process_list"])'
extra=()
suffix=
contraction=off
if [[ "$mode" == triton-ocml ]]; then
    suffix=-triton-ocml
    system_rocm=/opt/rocm/core-10.1/lib/llvm/amdgcn/bitcode
    triton_ocml="$("$py" -c 'from pathlib import Path; import triton; print(Path(triton.__file__).parent / "backends/amd/lib/ocml.bc")')"
    shadow="$PWD/$out/device-libs"
    mkdir -p "$shadow"
    for lib in "$system_rocm"/*.bc; do
        if [[ "${lib##*/}" != ocml.bc ]]; then
            ln -sfn "$lib" "$shadow/${lib##*/}"
        fi
    done
    ln -sfn "$triton_ocml" "$shadow/ocml.bc"
    sha256sum "$system_rocm/ocml.bc" "$triton_ocml" > "$out/ocml-checksums.log"
    extra=(--rocm-device-lib-path="$shadow")
elif [[ "$mode" == contract ]]; then
    suffix=-contract
    contraction=fast
elif [[ "$mode" == triton-exp || "$mode" == triton-exp-stress ]]; then
    suffix="-$mode"
    extra=(-DMATCH_TRITON_EXP_REDUCTION)
elif [[ "$mode" != system ]]; then
    exit 2
fi
timeout 90s /opt/rocm/core-10.1/bin/hipcc -std=c++20 --offload-arch=gfx90a -shared -fPIC -O3 \
    -ffp-contract="$contraction" -Rpass-analysis=kernel-resource-usage "${extra[@]}" "$src/packed_vocab_ce.hip" \
    -o "$out/libvector$suffix.so" > "$out/build$suffix.log" 2>&1
bench_args=()
if [[ "$mode" != system ]]; then
    bench_args=(--skip-triton-sweep)
fi
if [[ "$mode" == triton-exp-stress ]]; then
    bench_args+=(--stress)
fi
timeout --kill-after=12s 200s "$py" -m packed_vocab_exact_probe --library "$out/libvector$suffix.so" \
    --out "$out/operators$suffix.json" "${bench_args[@]}" > "$out/operators$suffix.log" 2>&1
