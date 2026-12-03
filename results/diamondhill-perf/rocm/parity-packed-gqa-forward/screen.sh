#!/usr/bin/env bash
# Runs on DiamondHill and survives the SSH session that launched it.
set -euo pipefail
job=$(cd -- "$1" && pwd)
label=${job##*/}
cd "$job"
exec 9>"$job/worker.lock"
flock -n 9 || exit 0
if [[ -f finished ]]; then exit 0; fi
printf '%s\n' "$$" > worker.pid
trap 'rc=$?; printf "%s\n" "$rc" > "$job/finished.tmp"; mv "$job/finished.tmp" "$job/finished"' EXIT
sha256sum --quiet --check SHA256SUMS
export NATIVE_QUERY_STACK="$job/code"
export PYTHONSAFEPATH=1
py=/home/pc/anaconda3/envs/gemma4-cpu/bin/python
table=runs/parity-ffn-strides/padded.csv

screen() {
    local hip=$1 mode=$2 stages=$3 rc
    if PAIRED_GATE_UP_STAGES="$stages" "$py" "$job/abba.py" run \
        --hip "$hip" --steps 4 --warmup 2 --label "$label-hip$hip" \
        --candidate "$mode" --out "$job/hip$hip.json" > "$job/hip$hip.log" 2>&1; then
        rc=0
    else
        rc=$?
    fi
    printf '%s\n' "$rc" > "$job/hip$hip.exit.tmp"
    mv "$job/hip$hip.exit.tmp" "$job/hip$hip.exit"
    return "$rc"
}

require_idle_package() {
    env -u PYTHONSAFEPATH -u PYTHONPATH amd-smi process -g "$@" --json |
        "$py" -c 'import json,sys; g=json.load(sys.stdin); assert len(g)==2 and not any(isinstance(p["process_info"],dict) for d in g for p in d["process_list"])'
}

orientation() {
    local hip=$1 direction=$2 rc
    local library=runs/parity-lt-runtime-tuning/libtune.so
    local extra=()
    shift 2
    if [[ ${FFN_DIRECT_OUTPUT:-0} == 1 ]]; then
        library="$job/liborientation.so"
        extra+=(--direct-row-output)
    fi
    cd /media/PM4500/skipllm/diamondhill-perf
    if (
        require_idle_package "$@" || exit 1
        export ROCR_VISIBLE_DEVICES="$hip" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
        export PYTHONSAFEPATH=1 PYTHONPATH="$job/code:$PWD/code"
        timeout --kill-after=12s 540s "$py" -m ffn_gradient_orientation_probe --direction "$direction" \
            --table runs/parity-ffn-strides/padded.csv --library "$library" \
            --out "$job/orientation-$direction.json" "${extra[@]}"
    ) >"$job/hip$hip.log" 2>&1; then
        rc=0
    else
        rc=$?
    fi
    printf '%s\n' "$rc" > "$job/hip$hip.exit"
    return "$rc"
}

shape_probe() {
    local hip=$1 rows=$2 probe=$3 output=$4 rc
    shift 4
    local smi=("$1" "$2")
    shift 2
    local order=()
    if [[ "$rows" == 32768 ]]; then order+=(--reverse); fi
    cd /media/PM4500/skipllm/diamondhill-perf
    if (
        require_idle_package "${smi[@]}" || exit 1
        export ROCR_VISIBLE_DEVICES="$hip" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
        export PYTHONPATH="$job/code:$PWD/code"
        timeout --kill-after=12s 420s "$py" -m "$probe" --rows "$rows" \
            --out "$job/$output-$rows.json" "${order[@]}" "$@"
    ) >"$job/hip$hip.log" 2>&1; then
        rc=0
    else
        rc=$?
    fi
    printf '%s\n' "$rc" > "$job/hip$hip.exit"
    return "$rc"
}

vocab_ce_probe() {
    local hip=$1 rows=$2 mode=$3 rc
    shift 3
    local comparison=()
    if [[ "$mode" == lds-balanced ]]; then
        comparison=(--comparison runs/parity-vocab-partial-retention/libpartial-tail.so)
    fi
    cd /media/PM4500/skipllm/diamondhill-perf
    if (
        require_idle_package "$@" || exit 1
        export ROCR_VISIBLE_DEVICES="$hip" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
        export PYTHONPATH="$job/code:$PWD/code"
        timeout --kill-after=12s 280s "$py" -m vocab_partial_retention_probe --rows "$rows" \
            --reference runs/parity-vocab-fused-exact/libfused.so --library "$job/libcandidate.so" \
            "--$mode" --out "$job/vocab-$mode-$rows.json" "${comparison[@]}"
    ) >"$job/hip$hip.log" 2>&1; then
        rc=0
    else
        rc=$?
    fi
    printf '%s\n' "$rc" > "$job/hip$hip.exit"
    return "$rc"
}

attention_pmc() {
    local hip=$1 rc mode
    shift
    cd /media/PM4500/skipllm/diamondhill-perf
    if (
        export ROCR_VISIBLE_DEVICES="$hip" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
        export PYTHONPATH="$job/code:$PWD/code"
        for mode in stock wide; do
            require_idle_package "$@" || exit 1
            timeout --kill-after=12s 160s env -u PYTHONSAFEPATH rocprofv3 \
                --output-directory "$job/attention-pmc-$mode" --output-format csv \
                --kernel-include-regex '^(serial_heads_dkv|wide_keys)$' --kernel-iteration-range '[2-4]' \
                --pmc 'SQ_INSTS_VALU_MFMA_BF16 SQ_VALU_MFMA_BUSY_CYCLES GRBM_GUI_ACTIVE' \
                --pmc 'SQ_INSTS_LDS SQ_LDS_BANK_CONFLICT SQ_INSTS_VMEM_RD SQ_WAVES' \
                --pmc 'FETCH_SIZE L2CacheHit' --pmc 'WRITE_SIZE' \
                -- "$py" -m attention_kv_wide_key_probe --rows 49152 --profile "$mode" \
                --library runs/parity-attention-layout-gcd6/liblayout.so || exit $?
        done
    ) >"$job/hip$hip.log" 2>&1; then
        rc=0
    else
        rc=$?
    fi
    printf '%s\n' "$rc" > "$job/hip$hip.exit"
    return "$rc"
}

pids=()
case "${2:-screen}" in
    screen)
        screen 6 native-aot-paired-gate-up-delta 2 & pids+=("$!")
        screen 0 native-aot-paired-gate-up-32 1 & pids+=("$!")
        screen 4 native-aot-query-delta 2 & pids+=("$!")
        screen 2 native-aot-kv-persistent 2 & pids+=("$!")
        ;;
    delta-schedule)
        screen 0 native-aot-query-delta-scheduled 2 & pids+=("$!")
        ;;
    ffn-orientation)
        # Keep the input- and weight-gradient searches on separate packages.
        orientation 0 dx 2 3 & pids+=("$!")
        orientation 4 dw 6 7 & pids+=("$!")
        ;;
    ffn-orientation-direct)
        /opt/rocm/bin/hipcc -O3 -shared -fPIC --offload-arch=gfx90a \
            "$job/code/vocab_lt_scan.cc" -lhipblaslt -o "$job/liborientation.so" > "$job/build.log" 2>&1
        FFN_DIRECT_OUTPUT=1 orientation 0 dx 2 3 & pids+=("$!")
        FFN_DIRECT_OUTPUT=1 orientation 4 dw 6 7 & pids+=("$!")
        ;;
    ffn-forward-pipeline)
        shape_probe 0 49152 ffn_forward_pipeline_probe ffn-pipeline 2 3 --table "$table" & pids+=("$!")
        shape_probe 4 32768 ffn_forward_pipeline_probe ffn-pipeline 6 7 --table "$table" & pids+=("$!")
        ;;
    ffn-weight-address)
        shape_probe 2 49152 ffn_weight_address_probe ffn-address 0 1 --table "$table" & pids+=("$!")
        shape_probe 6 32768 ffn_weight_address_probe ffn-address 4 5 --table "$table" & pids+=("$!")
        ;;
    ffn-pipeline-graph)
        shape_probe 0 49152 ffn_forward_pipeline_probe ffn-pipeline-graph 2 3 --table "$table" --graph & pids+=("$!")
        shape_probe 4 32768 ffn_forward_pipeline_probe ffn-pipeline-graph 6 7 --table "$table" --graph & pids+=("$!")
        ;;
    vocab-paired-lanes)
        timeout 160s /opt/rocm/core-10.1/bin/hipcc -std=c++20 --offload-arch=gfx90a -shared -fPIC -O3 \
            -ffp-contract=off -Rpass-analysis=kernel-resource-usage "$job/code/vocab_pair_ce.hip" \
            -o "$job/libcandidate.so" > "$job/build.log" 2>&1
        vocab_ce_probe 0 16384 paired-lanes 2 3 & pids+=("$!")
        vocab_ce_probe 4 8192 paired-lanes 6 7 & pids+=("$!")
        ;;
    vocab-lds|vocab-lds-tight|vocab-lds-balanced)
        timeout 160s /opt/rocm/core-10.1/bin/hipcc -std=c++20 --offload-arch=gfx90a -shared -fPIC -O3 \
            -ffp-contract=off -Rpass-analysis=kernel-resource-usage "$job/code/vocab_lds_ce.hip" \
            -o "$job/libcandidate.so" > "$job/build.log" 2>&1
        vocab_ce_probe 0 16384 "${2#vocab-}" 2 3 & pids+=("$!")
        vocab_ce_probe 4 8192 "${2#vocab-}" 6 7 & pids+=("$!")
        ;;
    vocab-dual-projection)
        ce_lib=runs/parity-vocab-fused-exact/libfused.so
        shape_probe 0 49152 vocab_dual_projection_probe vocab-dual 2 3 --table "$table" --library "$ce_lib" & pids+=("$!")
        shape_probe 4 32768 vocab_dual_projection_probe vocab-dual 6 7 --table "$table" --library "$ce_lib" & pids+=("$!")
        ;;
    vocab-wide-tune)
        tune_lib=runs/parity-lt-runtime-tuning/libtune.so
        shape_probe 2 49152 vocab_wide_projection_tune vocab-wide-tune 0 1 --table "$table" --library "$tune_lib" & pids+=("$!")
        shape_probe 6 32768 vocab_wide_projection_tune vocab-wide-tune 4 5 --table "$table" --library "$tune_lib" & pids+=("$!")
        ;;
    attention-wide-key)
        aot_lib=runs/parity-attention-layout-gcd6/liblayout.so
        shape_probe 0 49152 attention_kv_wide_key_probe attention-wide-key 2 3 --library "$aot_lib" & pids+=("$!")
        shape_probe 4 32768 attention_kv_wide_key_probe attention-wide-key 6 7 --library "$aot_lib" & pids+=("$!")
        ;;
    attention-wide-key-transpose)
        aot_lib=runs/parity-attention-layout-gcd6/liblayout.so
        shape_probe 2 49152 attention_kv_wide_key_probe attention-wide-key 0 1 --library "$aot_lib" --transpose & pids+=("$!")
        shape_probe 6 32768 attention_kv_wide_key_probe attention-wide-key 4 5 --library "$aot_lib" --transpose & pids+=("$!")
        ;;
    attention-wide-key-pmc)
        attention_pmc 0 2 3 & pids+=("$!")
        ;;
    attention-kv-issue)
        aot_lib=runs/parity-attention-layout-gcd6/liblayout.so
        shape_probe 0 49152 attention_kv_issue_probe attention-kv-issue 2 3 --library "$aot_lib" & pids+=("$!")
        shape_probe 4 32768 attention_kv_issue_probe attention-kv-issue 6 7 --library "$aot_lib" & pids+=("$!")
        ;;
    attention-kv-output-layout)
        aot_lib=runs/parity-attention-layout-gcd6/liblayout.so
        shape_probe 2 49152 attention_kv_issue_probe attention-kv-output 0 1 --library "$aot_lib" --mixed-outputs & pids+=("$!")
        shape_probe 6 32768 attention_kv_issue_probe attention-kv-output 4 5 --library "$aot_lib" --mixed-outputs & pids+=("$!")
        ;;
    attention-kv-operand-pack)
        aot_lib=runs/parity-attention-layout-gcd6/liblayout.so
        shape_probe 0 49152 attention_kv_operand_pack_probe attention-operand-pack 2 3 --library "$aot_lib" & pids+=("$!")
        shape_probe 4 32768 attention_kv_operand_pack_probe attention-operand-pack 6 7 --library "$aot_lib" & pids+=("$!")
        ;;
    attention-kv-word-pack)
        aot_lib=runs/parity-attention-layout-gcd6/liblayout.so
        shape_probe 0 49152 attention_kv_operand_pack_probe attention-word-pack 2 3 --library "$aot_lib" --word-load & pids+=("$!")
        shape_probe 4 32768 attention_kv_operand_pack_probe attention-word-pack 6 7 --library "$aot_lib" --word-load & pids+=("$!")
        ;;
    *) exit 2 ;;
esac
rc=0
for pid in "${pids[@]}"; do wait "$pid" || rc=1; done
exit "$rc"
