#!/bin/bash
set -euo pipefail
ulimit -c 0
cd /media/PM4500/skipllm/diamondhill-perf
py=/home/pc/anaconda3/envs/gemma4-cpu/bin/python
root=runs/parity-ffn-strides
table=runs/parity-large-micro-router-grain/b48-tuning-complete/tuning.csv
hip="$1"
mode="$2"
direction="$3"
shift 3
case "$hip" in
    0) smi=(2 3) ;;
    2) smi=(0 1) ;;
    4) smi=(6 7) ;;
    6) smi=(4 5) ;;
    *) exit 2 ;;
esac
export ROCR_VISIBLE_DEVICES="$hip" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export PYTHONPATH="$PWD/code/ffn-strides:$PWD/code/gemm-all-algorithms:$PWD/code"
mkdir -p "$root"
for rows in "$@"; do
    amd-smi process -g "${smi[@]}" --json | "$py" -c 'import json,sys; g=json.load(sys.stdin); assert len(g)==2 and not any(isinstance(p["process_info"],dict) for d in g for p in d["process_list"])'
    out="$root/$mode-$direction-$rows-hip$hip"
    mkdir "$out"
    profile=()
    flags=()
    case "$mode" in
        strides) ;;
        retune) table="$root/padded.csv"; flags=(--retune-pad 64) ;;
        retune-lt)
            table="$root/padded.csv"
            flags=(--retune-pad 64 --lt-library runs/parity-gemm-all-algorithms/libscan.so)
            ;;
        counters*)
            profile=(rocprofv3 --output-directory "$PWD/$out" --output-format csv --kernel-include-regex '^Cijk'
                     --kernel-iteration-range '[2-4]' --pmc 'FETCH_SIZE L2CacheHit' --pmc 'WRITE_SIZE'
                     --pmc 'SQ_INSTS_VALU_MFMA_BF16 SQ_VALU_MFMA_BUSY_CYCLES GRBM_GUI_ACTIVE' --)
            flags=(--counters)
            if [[ "$mode" == counters-padded ]]; then flags+=(--counter-pad 64); fi
            ;;
        *) exit 2 ;;
    esac
    timeout --kill-after=12s 180s "${profile[@]}" "$py" -m ffn_stride_probe --rows "$rows" \
        --direction "$direction" --table "$table" --out "$out/operators.json" "${flags[@]}" > "$out/run.log" 2>&1
done
