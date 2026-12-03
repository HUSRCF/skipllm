#!/bin/bash
set -euo pipefail
ulimit -c 0
cd /media/PM4500/skipllm/diamondhill-perf
root=runs/parity-vocab-layout-scan
py=/home/pc/anaconda3/envs/gemma4-cpu/bin/python
hip="${3:-0}"
case "$hip" in
    0) smi=(2 3) ;;
    2) smi=(0 1) ;;
    4) smi=(6 7) ;;
    6) smi=(4 5) ;;
    *) exit 2 ;;
esac
export ROCR_VISIBLE_DEVICES="$hip" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export PYTHONPATH="$PWD/code/vocab-layout-scan:$PWD/code/gemm-all-algorithms:$PWD/code/tail-micro-validation:$PWD/code"
mode="$1"
case "$mode" in
    install)
        sdk=runs/vendor-rocm102
        mkdir -p "$sdk"
        "$py" -m pip install --no-deps --no-cache-dir --index-url https://stable.repo.amd.com/rocm/whl-next/ \
            --target "$sdk/site" rocm-sdk-libraries==10.2.0 rocm-sdk-device-gfx90a==10.2.0
        "$py" -m pip install --no-deps --no-cache-dir --index-url https://stable.repo.amd.com/rocm/whl-next/ \
            --target "$sdk/core-site" rocm-sdk-core==10.2.0
        exit
        ;;
    incumbent)
        flags=(--base runs/parity-large-micro-router-grain/b48-tuning-complete/tuning.csv)
        ;;
    untuned) flags=() ;;
    rocm102|rocm102-full|rocm102-gemm)
        lib_dir="$PWD/runs/vendor-rocm102/site/_rocm_sdk_libraries/lib"
        test -d "$lib_dir"
        flags=(--libraries "$lib_dir")
        if [[ "$mode" != rocm102 ]]; then
            core_dir="$PWD/runs/vendor-rocm102/core-site/_rocm_sdk_core/lib"
            test -d "$core_dir"
        fi
        if [[ "$mode" == rocm102-gemm ]]; then
            isolated="$PWD/runs/vendor-rocm102/gemm-lib"
            mkdir -p "$isolated"
            for entry in librocblas.so.5 libhipblaslt.so.1 libtensilelite-host.so.1 liborigami.so.1 librocroller.so.1 rocblas hipblaslt; do
                test -e "$lib_dir/$entry"
                if [[ ! -e "$isolated/$entry" ]]; then
                    ln -s "$lib_dir/$entry" "$isolated/$entry"
                fi
            done
            lib_dir="$isolated"
        fi
        export LD_LIBRARY_PATH="$lib_dir${core_dir:+:$core_dir:$core_dir/rocm_sysdeps/lib:$core_dir/llvm/lib}${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
        ;;
    *) exit 2 ;;
esac
amd-smi process -g "${smi[@]}" --json | "$py" -c 'import json,sys;x=json.load(sys.stdin);assert len(x)==2 and not any(isinstance(p["process_info"],dict) for d in x for p in d["process_list"])'
tag="${2:-}"
out="$root/version-$mode${tag:+-$tag}"
mkdir "$out"
limit=120
if [[ "$tag" == tuned* ]]; then
    flags+=(--tune-out "$out/tuning.csv")
    limit=600
    case "$tag" in
        tuned32) flags+=(--workload projection --rows 32768) ;;
        tuned48) flags+=(--workload projection --rows 49152) ;;
        tuned-head) flags+=(--workload vocabulary) ;;
        *) exit 2 ;;
    esac
fi
if [[ "$tag" == replay-tuned ]]; then
    flags+=(--base "$root/rocm102-retuned.csv")
elif [[ "$tag" == replay-projections ]]; then
    flags+=(--workload projection)
    if [[ "$mode" == rocm102-gemm ]]; then
        flags+=(--base "$root/rocm102-retuned-projections.csv")
    fi
fi
timeout --kill-after=12s "${limit}s" "$py" -m gemm_release_probe --out "$out/operators.json" \
    "${flags[@]}" > "$out/operators.log" 2>&1
