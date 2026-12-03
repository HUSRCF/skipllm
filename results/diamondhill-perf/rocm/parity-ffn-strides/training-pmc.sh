#!/bin/bash
set -euo pipefail
ulimit -c 0
cd /media/PM4500/skipllm/diamondhill-perf
hip="$1"
rows="$2"
case "$hip" in
    0) smi=(2 3) ;;
    2) smi=(0 1) ;;
    4) smi=(6 7) ;;
    6) smi=(4 5) ;;
    *) exit 2 ;;
esac
py=/home/pc/anaconda3/envs/gemma4-cpu/bin/python
export ROCR_VISIBLE_DEVICES="$hip" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export PYTHONPATH="$PWD/code/projection-production-pmc:$PWD/code/ffn-strides:$PWD/code/gemm-all-algorithms:$PWD/code"
root=runs/parity-ffn-strides
for direction in gate-up-forward gate-up-dx gate-up-dw down-forward down-dx down-dw; do
    amd-smi process -g "${smi[@]}" --json | "$py" -c 'import json,sys; g=json.load(sys.stdin); assert len(g)==2 and not any(isinstance(p["process_info"],dict) for d in g for p in d["process_list"])'
    out="$root/training-pmc-$direction-$rows-hip$hip"
    mkdir "$out"
    timeout --kill-after=12s 160s rocprofv3 --output-directory "$PWD/$out" --output-format csv \
        --kernel-include-regex '^Cijk' --kernel-iteration-range '[2-4]' \
        --pmc 'FETCH_SIZE L2CacheHit' --pmc WRITE_SIZE \
        --pmc 'SQ_INSTS_VALU_MFMA_BF16 SQ_VALU_MFMA_BUSY_CYCLES GRBM_GUI_ACTIVE' -- \
        "$py" -m ffn_stride_probe --rows "$rows" --direction "$direction" --table "$root/padded.csv" \
        --training-counters --out "$out/operators.json" >"$out/run.log" 2>&1
done
