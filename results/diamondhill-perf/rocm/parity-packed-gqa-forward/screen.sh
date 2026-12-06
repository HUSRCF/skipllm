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
if [[ -f "$job/after" ]]; then
    read -r dependency < "$job/after"
    timeout 30m python3 - "$(dirname -- "$job")/$dependency" <<'PY'
from pathlib import Path
import sys
import time

job = Path(sys.argv[1])
while not (job / "finished").is_file():
    try:
        pid = int((job / "worker.pid").read_text())
        alive = str(job).encode() in (Path("/proc") / str(pid) / "cmdline").read_bytes()
    except FileNotFoundError:
        alive = False
    if not alive and not (job / "finished").is_file():
        raise SystemExit(f"Dependency exited without a completion record: {job}")
    time.sleep(5)
PY
fi
export NATIVE_QUERY_STACK="$job/code"
export PYTHONSAFEPATH=1
py=/home/pc/anaconda3/envs/gemma4-cpu/bin/python
table=runs/parity-ffn-strides/padded.csv

screen() {
    local hip=$1 mode=$2 stages=$3 control=${4:-native-aot-shared-query} steps=${5:-4} warmup=${6:-2} rc
    if PAIRED_GATE_UP_STAGES="$stages" "$py" "$job/abba.py" run \
        --hip "$hip" --steps "$steps" --warmup "$warmup" --seed "${SEED:-379}" --label "$label-hip$hip" \
        --control "$control" --candidate "$mode" --out "$job/hip$hip.json" > "$job/hip$hip.log" 2>&1; then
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

merge_gemm_tables() {
    python3 - "$@" <<'PY'
import csv
import sys
from pathlib import Path

base, output, *additions = map(Path, sys.argv[1:])
with base.open() as file:
    table = {tuple(row[:2]): row for row in csv.reader(file) if row}
for extra in additions:
    with extra.open() as file:
        for row in csv.reader(file):
            key = tuple(row[:2])
            if row[0] == "Validator":
                if table.get(key) != row:
                    raise ValueError(f"GEMM version mismatch for {key}")
            elif key in table:
                raise ValueError(f"Gate tuning would replace an existing choice for {key}")
            else:
                table[key] = row
with output.open("w") as file:
    csv.writer(file, lineterminator="\n").writerows(table.values())
PY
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
    qwen-prebuilt-indices|qwen-known-active-width|qwen-sparse-kl-precomputed)
        hip=2
        package=(0 1)
        qwen_root=/media/PM4500/skipllm
        sft_base="$qwen_root/diamondhill-perf/runs/qwen35-4b-sft-retained-fla-dp4-bxw42hm2"
        export PYTORCH_ALLOC_CONF=expandable_segments:True
        kinds=(math fineweb)
        comparison=(--compare-token-indices "$sft_base/tuning.csv")
        case "$2" in
            qwen-known-active-width)
                kinds=(fineweb)
                comparison=(--compare-active-width "$sft_base/tuning.csv")
                ;;
            qwen-sparse-kl-precomputed)
                hip=0
                package=(2 3)
                comparison=(--compare-sparse-short-kl "$sft_base/tuning.csv" --sparse-kl-precomputed)
                ;;
        esac
        export ROCR_VISIBLE_DEVICES="$hip" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
        export PYTHONPATH="$job/qwen-policy:$sft_base/code:$qwen_root/qwen35-reader-pilot/deps/fla-0.6.0:$job/code"
        for kind in "${kinds[@]}"; do
            require_idle_package "${package[@]}"
            timeout --kill-after=12s 5m "$py" -P "$job/qwen-sft-profile.py" \
                --model "$qwen_root/models/Qwen3.5-4B" --data "$sft_base/registered" --kind "$kind" \
                --math-width 256 "${comparison[@]}" \
                --out "$job/$2-$kind.json" > "$job/$2-$kind.log" 2>&1
        done
        ;;
    qwen-middle-checkpoints-dp4|qwen-middle-checkpoints-stress|qwen-prebuilt-indices-dp4|qwen-fast-sft-stress|qwen-math-padding-stress|qwen-math-gate-dp4|qwen-route-width-dp4|qwen-route-width-stress|qwen-swiglu-stress|qwen-writer-graph-dp4|qwen-writer-blocks-dp4|qwen-sft-embedding-dp4|qwen-tail-dp4|qwen-tail-packed-long|qwen-deferred-math-dp4)
        qwen_root=/media/PM4500/skipllm
        sft_base="$qwen_root/diamondhill-perf/runs/qwen35-4b-sft-retained-fla-dp4-bxw42hm2"
        export ROCR_VISIBLE_DEVICES=4,5,6,7 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
        export PYTHONPATH="$job/qwen-policy:$sft_base/code:$qwen_root/qwen35-reader-pilot/deps/fla-0.6.0"
        export PYTORCH_ALLOC_CONF=expandable_segments:True
        packages=(6 7 4 5)
        module=sft_retained_fla
        max_steps=8
        policies=(both none none both)
        if [[ "$2" == qwen-*-stress ]]; then
            module=sft_middle_checkpoint_stress
            max_steps=64
        fi
        if [[ "$2" == qwen-prebuilt-indices-dp4 ]]; then
            policies=(none indexed indexed none)
        elif [[ "$2" == qwen-fast-sft-stress ]]; then
            policies=(both indexed indexed both)
        elif [[ "$2" == qwen-math-padding-stress ]]; then
            policies=(pad64 pad32 pad32 pad64)
        elif [[ "$2" == qwen-math-gate-dp4 ]]; then
            policies=(gate-base gate-tuned gate-tuned gate-base)
            max_steps=16
            merge_gemm_tables "$sft_base/tuning.csv" "$job/tuning-math-gates.csv" "$job"/tuning-math*-additions.csv
        elif [[ "$2" == qwen-route-width-dp4 ]]; then
            policies=(route-base route-prefetch route-cache route-cache route-prefetch route-base)
            max_steps=16
        elif [[ "$2" == qwen-route-width-stress ]]; then
            policies=(route-base route-cache route-cache route-base)
        elif [[ "$2" == qwen-swiglu-stress ]]; then
            policies=(route-cache route-lookup route-lookup route-cache)
            export ROCR_VISIBLE_DEVICES=0,1,2,3
            export PYTHONPATH="$PYTHONPATH:$job/code"
            packages=(2 3 0 1)
        elif [[ "$2" == qwen-writer-*-dp4 ]]; then
            policies=(route-cache route-graph route-graph route-cache)
            export PYTHONPATH="$PYTHONPATH:$job/code"
        elif [[ "$2" == qwen-sft-embedding-dp4 ]]; then
            policies=(route-cache route-embed route-embed route-cache)
            max_steps=16
            export PYTHONPATH="$PYTHONPATH:$job/code"
        elif [[ "$2" == qwen-tail-dp4 ]]; then
            policies=(route-cache route-tail-packed route-tail-split-projections route-tail-split-projections route-tail-packed route-cache)
            max_steps=16
            export PYTHONPATH="$PYTHONPATH:$job/code"
        elif [[ "$2" == qwen-tail-packed-long ]]; then
            policies=(route-tail-packed route-cache)
            max_steps=64
            export PYTHONPATH="$PYTHONPATH:$job/code"
        elif [[ "$2" == qwen-deferred-math-dp4 ]]; then
            policies=(route-cache route-deferred-math)
            max_steps=4
            export PYTHONPATH="$PYTHONPATH:$job/code"
        fi
        arm=0
        for policy in "${policies[@]}"; do
            require_idle_package "${packages[@]:0:2}"
            require_idle_package "${packages[@]:2:2}"
            arm=$((arm + 1))
            name="qwen-middle-dp4-$arm-$policy"
            checkpoint=(--checkpoint-long-middle-only)
            if [[ "$policy" != both ]]; then checkpoint+=(--long-middle-checkpoint none); fi
            if [[ "$policy" == indexed || "$policy" == pad* || "$policy" == gate-* || "$policy" == route-* ]]; then
                checkpoint+=(--precompute-token-indices)
            fi
            if [[ "$policy" == route-prefetch || "$policy" == route-cache || "$policy" == route-lookup || "$policy" == route-graph || "$policy" == route-embed || "$policy" == route-tail-* || "$policy" == route-deferred-math ]]; then
                checkpoint+=(--prefetch-route-width)
            fi
            if [[ "$policy" == route-cache || "$policy" == route-lookup || "$policy" == route-graph || "$policy" == route-embed || "$policy" == route-tail-* || "$policy" == route-deferred-math ]]; then checkpoint+=(--cache-math-batches); fi
            if [[ "$policy" == route-lookup ]]; then checkpoint+=(--probe-lookup-swiglu); fi
            if [[ "$2" == qwen-writer-*-dp4 || "$2" == qwen-sft-embedding-dp4 || "$2" == qwen-tail-* ]]; then
                checkpoint+=(--probe-first-update-audit)
            fi
            if [[ "$2" == qwen-deferred-math-dp4 ]]; then
                checkpoint+=(--probe-first-update-audit --probe-dp4-sync-audit)
            fi
            if [[ "$policy" == route-deferred-math ]]; then checkpoint+=(--probe-deferred-math-projections); fi
            if [[ "$policy" == route-tail-* ]]; then checkpoint+=(--online-tail-mode "${policy#route-tail-}"); fi
            if [[ "$policy" == route-embed ]]; then checkpoint+=(--probe-sparse-embedding); fi
            if [[ "$policy" == route-graph ]]; then
                checkpoint+=(--probe-writer-graph)
                if [[ "$2" == qwen-writer-blocks-dp4 ]]; then checkpoint+=(--probe-writer-graph-eager-embedding); fi
            fi
            if [[ "$policy" == pad* ]]; then checkpoint+=(--math-pad-to-multiple "${policy#pad}"); fi
            gemm_table="$sft_base/tuning.csv"
            if [[ "$policy" == gate-tuned ]]; then gemm_table="$job/tuning-math-gates.csv"; fi
            timeout --kill-after=15s 10m "$py" -m torch.distributed.run --standalone --nproc-per-node=4 \
                -m "$module" worker --mode dyn20_32 --model "$qwen_root/models/Qwen3.5-4B" \
                --data "$sft_base/registered" --out "$job/$name" --bf16-zero --fla-conv-backward \
                --no-vocab-checkpoint --gemm-table "$gemm_table" --precompute-batch-counts \
                --chunk 512 --math-micro-per-step 8 --batch-math 2 --batch-fineweb 1 --router-mask-warmup 0 \
                --max-steps "$max_steps" --benchmark-warmup 2 --benchmark-eval --eval-batch 2 --log-every 1 \
                "${checkpoint[@]}" > "$job/$name.log" 2>&1
        done
        ;;
    qwen-middle-checkpoints)
        require_idle_package 6 7
        qwen_root=/media/PM4500/skipllm
        sft_base="$qwen_root/diamondhill-perf/runs/qwen35-4b-sft-retained-fla-dp4-bxw42hm2"
        ROCR_VISIBLE_DEVICES=4 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
            PYTHONPATH="$sft_base/code:$qwen_root/qwen35-reader-pilot/deps/fla-0.6.0:$job/code" \
            PYTORCH_ALLOC_CONF=expandable_segments:True timeout --kill-after=12s 400s \
            "$py" -P "$job/qwen-sft-profile.py" \
            --model "$qwen_root/models/Qwen3.5-4B" --data "$sft_base/registered" --kind fineweb \
            --compare-middle-checkpoints "$sft_base/tuning.csv" --out "$job/qwen-middle-checkpoints-hip4.json" \
            > "$job/qwen-middle-checkpoints-hip4.log" 2>&1
        ;;
    qwen-route-width-prefetch|qwen-route-width-prefetch-wide|qwen-lookup-swiglu|qwen-lookup-swiglu-backward|qwen-concurrent-readers|qwen-graphed-writer|qwen-graphed-writer-updates|qwen-graphed-writer-guarded|qwen-graphed-writer-guarded-timing|qwen-graphed-blocks-updates|qwen-graphed-blocks-timing|qwen-graphed-blocks-timing-t256|qwen-fla-query-key-replay|qwen-fla-wy-replay|qwen-sft-embedding-replay|qwen-tripled-tail-*|qwen-compact-ffn-math|qwen-grouped-delta-*|qwen-deferred-sft-projections*)
        qwen_root=/media/PM4500/skipllm
        sft_base="$qwen_root/diamondhill-perf/runs/qwen35-4b-sft-retained-fla-dp4-bxw42hm2"
        export PYTHONPATH="$job/qwen-policy:$sft_base/code:$qwen_root/qwen35-reader-pilot/deps/fla-0.6.0:$job/code"
        export PYTORCH_ALLOC_CONF=expandable_segments:True
        replay_microbatch() (
            local hip=$1 kind=$2 width=$3 rc=0
            export ROCR_VISIBLE_DEVICES="$hip" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
            timeout --kill-after=12s 5m "$py" -P "$job/qwen-sft-profile.py" \
                --model "$qwen_root/models/Qwen3.5-4B" --data "$sft_base/registered" --kind "$kind" \
                --math-width "$width" "$comparison" "$sft_base/tuning.csv" "${options[@]}" \
                --out "$job/$output-$width.json" || rc=$?
            printf '%s\n' "$rc" > "$job/hip$hip.exit"
            return "$rc"
        )
        devices=(0 2)
        packages=(2 3 0 1)
        widths=(192 256)
        kinds=(math math)
        comparison=--compare-route-width-prefetch
        output=qwen-route-width
        options=()
        case "$2" in
            qwen-fla-query-key-replay)
                devices=(2 4 6)
                packages=(0 1 6 7 4 5)
                widths=(192 256 1024)
                kinds=(math math fineweb)
                comparison=--compare-fla-query-key
                output=$2
                ;;
            qwen-fla-wy-replay)
                devices=(2)
                packages=(0 1)
                widths=(192)
                kinds=(math)
                comparison=--compare-fla-wy
                output=$2
                ;;
            qwen-tripled-tail-*)
                devices=(6)
                packages=(4 5)
                if [[ "$2" == *-entry-* ]]; then
                    devices=(0)
                    packages=(2 3)
                fi
                widths=(256)
                kinds=(math)
                if [[ "$2" == *-fineweb ]]; then
                    widths=(1024)
                    kinds=(fineweb)
                fi
                comparison=--compare-tripled-tail
                if [[ "$2" == qwen-tripled-tail-split-* ]]; then
                    comparison=--compare-tripled-tail-split
                fi
                output=$2
                ;;
            qwen-sft-embedding-replay)
                devices=(2 6)
                packages=(0 1 4 5)
                widths=(192 1024)
                kinds=(math fineweb)
                comparison=--compare-sparse-embedding
                output=$2
                ;;
            qwen-route-width-prefetch-wide) widths=(320 448) ;;
            qwen-concurrent-readers)
                comparison=--compare-concurrent-readers
                output=qwen-concurrent-readers
                ;;
            qwen-compact-ffn-math)
                comparison=--compare-compact-math-ffn
                output=$2
                ;;
            qwen-deferred-sft-projections|qwen-deferred-sft-projections-all|qwen-deferred-sft-projections-vocab|qwen-deferred-sft-projections-all-and-vocab|qwen-deferred-sft-projections-guarded|qwen-deferred-sft-projections-copy-down)
                widths=(256 1024)
                kinds=(math fineweb)
                comparison=--compare-deferred-projections
                if [[ "$2" == qwen-deferred-sft-projections-guarded ]]; then
                    options+=(--deferred-projection-group all-and-vocab --keep-final-down-backward)
                elif [[ "$2" == qwen-deferred-sft-projections-copy-down ]]; then
                    options+=(--deferred-projection-group all-and-vocab --copy-deferred-down-gradient)
                elif [[ "$2" != qwen-deferred-sft-projections ]]; then
                    options+=(--deferred-projection-group "${2#qwen-deferred-sft-projections-}")
                fi
                output=$2
                ;;
            qwen-grouped-delta-replay|qwen-grouped-delta-matched-local|qwen-grouped-delta-paired-local)
                widths=(256 1024)
                kinds=(math fineweb)
                comparison=--compare-grouped-delta
                if [[ "$2" == qwen-grouped-delta-matched-local ]]; then
                    options+=(--grouped-delta-layout matched_local)
                elif [[ "$2" == qwen-grouped-delta-paired-local ]]; then
                    options+=(--grouped-delta-layout paired_local)
                fi
                output=$2
                ;;
            qwen-graphed-writer|qwen-graphed-writer-updates|qwen-graphed-writer-guarded|qwen-graphed-writer-guarded-timing)
                devices=(4 6)
                packages=(6 7 4 5)
                comparison=--compare-graphed-writer
                output=qwen-graphed-writer
                if [[ "$2" == qwen-graphed-writer-updates || "$2" == qwen-graphed-writer-guarded ]]; then
                    options+=(--audit-graphed-writer-updates)
                    output=qwen-graphed-writer-updates
                fi
                if [[ "$2" == qwen-graphed-writer-guarded* ]]; then
                    options+=(--guard-graphed-writer-gradients)
                    output=$2
                fi
                ;;
            qwen-graphed-blocks-updates|qwen-graphed-blocks-timing*)
                devices=(0)
                packages=(2 3)
                widths=(192)
                kinds=(math)
                comparison=--compare-graphed-writer
                output=$2
                options=(--guard-graphed-writer-gradients --writer-graph-eager-embedding)
                if [[ "$2" == qwen-graphed-blocks-updates ]]; then options+=(--audit-graphed-writer-updates); fi
                if [[ "$2" == qwen-graphed-blocks-timing-t256 ]]; then
                    devices=(2)
                    packages=(0 1)
                    widths=(256)
                fi
                ;;
            qwen-lookup-swiglu|qwen-lookup-swiglu-backward)
                widths=(256 1024)
                kinds=(math fineweb)
                comparison="--compare-${2#qwen-}"
                output="$2"
                ;;
        esac
        for index in "${!devices[@]}"; do
            require_idle_package "${packages[@]:$((index * 2)):2}"
        done
        for index in "${!devices[@]}"; do
            hip=${devices[index]}
            replay_microbatch "$hip" "${kinds[index]}" "${widths[index]}" > "$job/hip$hip.log" 2>&1 & pids+=("$!")
        done
        ;;
    qwen-delta-gate-gemms|qwen-delta-gate-gemms-math|qwen-backbone-gemms)
        cd /media/PM4500/skipllm/diamondhill-perf
        base_table=runs/qwen35-4b-sft-retained-fla-dp4-bxw42hm2/tuning.csv
        selection=--trace-delta-gates
        output=qwen-delta-gates
        top_shapes=12
        scan_projections() {
            local hip=$1 rc=0 kind
            shift
            for kind in "$@"; do
                ROCR_VISIBLE_DEVICES="$hip" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
                    PYTHONPATH="$job/code:$PWD/code" timeout --kill-after=12s 8m "$py" -P "$job/qwen-sft-gemm-scan.py" \
                    --trace "$job/qwen-gemm-$kind.json" "$selection" --base-table "$base_table" \
                    --library runs/parity-lt-runtime-tuning/libtune.so --solutions 128 --top-shapes "$top_shapes" \
                    --out "$job/$output-$kind.json" --table "$job/$output-$kind.csv" || { rc=$?; break; }
            done
            printf '%s\n' "$rc" > "$job/hip$hip.exit"
            return "$rc"
        }
        if [[ "$2" == qwen-backbone-gemms ]]; then
            require_idle_package 6 7
            require_idle_package 4 5
            selection=--trace-backbone
            output=qwen-backbone-gemms
            top_shapes=18
            scan_projections 4 math192 math320 > "$job/hip4.log" 2>&1 & pids+=("$!")
            scan_projections 6 fineweb math256 > "$job/hip6.log" 2>&1 & pids+=("$!")
        else
            require_idle_package 2 3
            require_idle_package 0 1
            kinds=(math256 fineweb)
            if [[ "$2" == qwen-delta-gate-gemms-math ]]; then kinds=(math192 math320); fi
            scan_projections 0 "${kinds[0]}" > "$job/hip0.log" 2>&1 & pids+=("$!")
            scan_projections 2 "${kinds[1]}" > "$job/hip2.log" 2>&1 & pids+=("$!")
        fi
        ;;
    qwen-delta-gate-replay|qwen-delta-gate-replay-math|qwen-backbone-replay)
        qwen_root=/media/PM4500/skipllm
        sft_base="$qwen_root/diamondhill-perf/runs/qwen35-4b-sft-retained-fla-dp4-bxw42hm2"
        export PYTHONPATH="$job/qwen-policy:$sft_base/code:$qwen_root/qwen35-reader-pilot/deps/fla-0.6.0:$job/code"
        export PYTORCH_ALLOC_CONF=expandable_segments:True
        replay_projection_table() (
            local hip=$1 scan=$2 kind=math width=256 table rc arm i=0
            local candidate="$job/tuning-$scan.csv"
            if [[ "$projection_output" == qwen-backbone-replay ]]; then candidate="$job/tuning-backbone.csv"; fi
            if [[ "$scan" == fineweb ]]; then kind=fineweb; else width=${scan#math}; fi
            export ROCR_VISIBLE_DEVICES="$hip" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
            for arm in control candidate candidate control; do
                i=$((i + 1))
                table="$sft_base/tuning.csv"
                if [[ "$arm" == candidate ]]; then table="$candidate"; fi
                rc=0
                timeout --kill-after=12s 4m "$py" -P "$job/qwen-sft-profile.py" \
                    --model "$qwen_root/models/Qwen3.5-4B" --data "$sft_base/registered" --kind "$kind" \
                    --math-width "$width" --replay-gemm-table "$table" \
                    --out "$job/$projection_output-$scan-$i-$arm.json" > "$job/$projection_output-$scan-$i-$arm.log" 2>&1 || rc=$?
                if [[ "$rc" != 0 ]]; then break; fi
            done
            printf '%s\n' "$rc" > "$job/hip$hip.exit"
            return "$rc"
        )
        if [[ "$2" == qwen-backbone-replay ]]; then
            require_idle_package 6 7
            require_idle_package 4 5
            cmp "$sft_base/tuning.csv" "$job/tuning-base.csv"
            projection_output=qwen-backbone-replay
            (replay_projection_table 4 math192 && replay_projection_table 4 math320) > "$job/hip4.log" 2>&1 & pids+=("$!")
            (replay_projection_table 6 fineweb && replay_projection_table 6 math256) > "$job/hip6.log" 2>&1 & pids+=("$!")
        else
            kinds=(math256 fineweb)
            if [[ "$2" == qwen-delta-gate-replay-math ]]; then kinds=(math192 math320); fi
            for kind in "${kinds[@]}"; do
                merge_gemm_tables "$sft_base/tuning.csv" "$job/tuning-$kind.csv" "$job/tuning-$kind-additions.csv"
            done
            require_idle_package 2 3
            require_idle_package 0 1
            projection_output=qwen-delta-replay
            replay_projection_table 0 "${kinds[0]}" > "$job/hip0.log" 2>&1 & pids+=("$!")
            replay_projection_table 2 "${kinds[1]}" > "$job/hip2.log" 2>&1 & pids+=("$!")
        fi
        ;;
    writer-qkv-weight)
        cd /media/PM4500/skipllm/diamondhill-perf
        /opt/rocm/bin/hipcc -O3 -fPIC -shared --offload-arch=gfx90a "$job/code/vocab_lt_scan.cc" \
            -lhipblaslt -o "$job/libwriter-qkv.so"
        run_writer_qkv() {
            local hip=$1 rows=$2 rc
            shift 2
            if ROCR_VISIBLE_DEVICES="$hip" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
                PYTHONPATH="$job/code:$PWD/code" timeout --kill-after=12s 360s \
                "$py" -m writer_qkv_weight_probe --rows "$rows" --table "$table" \
                --library "$job/libwriter-qkv.so" --out "$job/writer-qkv-hip$hip.json" "$@"; then
                rc=0
            else
                rc=$?
            fi
            printf '%s\n' "$rc" > "$job/hip$hip.exit.tmp"
            mv "$job/hip$hip.exit.tmp" "$job/hip$hip.exit"
            return "$rc"
        }
        require_idle_package 6 7
        require_idle_package 4 5
        run_writer_qkv 4 49152 > "$job/hip4.log" 2>&1 & pids+=("$!")
        run_writer_qkv 6 32768 --reverse > "$job/hip6.log" 2>&1 & pids+=("$!")
        ;;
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
    ffn-interleaved-swiglu)
        shape_probe 4 49152 ffn_interleaved_swiglu_probe ffn-interleaved-swiglu 6 7 --table "$table" & pids+=("$!")
        shape_probe 6 32768 ffn_interleaved_swiglu_probe ffn-interleaved-swiglu 4 5 --table "$table" & pids+=("$!")
        ;;
    ffn-interleaved-identity)
        shape_probe 4 49152 ffn_interleaved_swiglu_probe ffn-interleaved-identity 6 7 --table "$table" \
            --grains 1 512 1024 2048 & pids+=("$!")
        ;;
    ffn-swiglu-reciprocal)
        shape_probe 4 49152 swiglu_reciprocal_probe ffn-swiglu-reciprocal 6 7 & pids+=("$!")
        shape_probe 6 32768 swiglu_reciprocal_probe ffn-swiglu-reciprocal 4 5 & pids+=("$!")
        ;;
    ffn-swiglu-reciprocal-all)
        shape_probe 4 49152 swiglu_reciprocal_probe ffn-swiglu-reciprocal-all 6 7 --all-upstream & pids+=("$!")
        ;;
    ffn-weight-concurrent|ffn-weight-output-split|ffn-weight-down-split)
        timeout 160s /opt/rocm/bin/hipcc -O3 -shared -fPIC --offload-arch=gfx90a -DSKIPLLM_PREPARED_GEMM \
            "$job/code/vocab_lt_scan.cc" -lhipblaslt -o "$job/libffn-weight-concurrent.so" > "$job/build.log" 2>&1
        scan=runs/parity-lt-runtime-tuning
        if [[ "$2" != ffn-weight-concurrent ]]; then
            projection=gate-up
            if [[ "$2" == ffn-weight-down-split ]]; then projection=down; fi
            for rows in 49152 32768; do
                if [[ "$rows" == 49152 ]]; then recorded_hip=4; else recorded_hip=6; fi
                shape_probe 0 "$rows" ffn_weight_concurrent_probe "$2" 2 3 --table "$table" \
                    --algorithms "$scan/projections-$rows-hip$recorded_hip-training.json" \
                    --library "$job/libffn-weight-concurrent.so" --split-output "$projection"
            done
        else
            shape_probe 4 49152 ffn_weight_concurrent_probe ffn-weight-concurrent 6 7 --table "$table" \
                --algorithms "$scan/projections-49152-hip4-training.json" --library "$job/libffn-weight-concurrent.so" & pids+=("$!")
            shape_probe 6 32768 ffn_weight_concurrent_probe ffn-weight-concurrent 4 5 --table "$table" \
                --algorithms "$scan/projections-32768-hip6-training.json" --library "$job/libffn-weight-concurrent.so" & pids+=("$!")
        fi
        ;;
    ffn-deferred-train)
        screen 2 native-aot-deferred-ffn-grad 2 native-aot-isolated-ffn-grad & pids+=("$!")
        ;;
    ffn-deferred-down-train)
        screen 4 native-aot-deferred-down-grad 2 native-aot-deferred-ffn-grad 8 3 & pids+=("$!")
        ;;
    ffn-deferred-long)
        screen 2 native-aot-deferred-ffn-grad 2 native-aot-isolated-ffn-grad 32 8 & pids+=("$!")
        ;;
    ffn-deferred-exact-stack)
        screen 0 native-aot-deferred-exact-stack 2 native-aot-deferred-ffn-grad 8 3 & pids+=("$!")
        ;;
    ffn-deferred-trace)
        export TRACE_NATIVE_DIR="$job/timeline" TRACE_STEP=4 STEPS=5 WARMUP=3 RUN_PREFIX="$label-hip0"
        bash "$job/train.sh" 0 native-aot-isolated-ffn-grad native-aot-deferred-ffn-grad > "$job/timeline.log" 2>&1
        PYTHONPATH="$job/code" "$py" -m ffn_deferred_timeline "$job/timeline" --out "$job/timeline.json"
        ;;
    ffn-deferred-cu-mask)
        shape_probe 0 49152 ffn_deferred_cu_probe ffn-cu-mask 2 3 --tuning-table "$table" & pids+=("$!")
        shape_probe 2 32768 ffn_deferred_cu_probe ffn-cu-mask 0 1 --tuning-table "$table" & pids+=("$!")
        ;;
    ffn-deferred-cu-control)
        shape_probe 0 49152 ffn_deferred_cu_probe ffn-cu-control 2 3 --tuning-table "$table" --cu-counts 96 100 104 & pids+=("$!")
        shape_probe 2 32768 ffn_deferred_cu_probe ffn-cu-control 0 1 --tuning-table "$table" --cu-counts 96 100 104 & pids+=("$!")
        ;;
    ffn-deferred-attention)
        screen 0 native-aot-deferred-attention-grad 2 native-aot-deferred-ffn-grad 8 3 & pids+=("$!")
        ;;
    ffn-deferred-priority)
        screen 4 native-aot-deferred-priority-main-grad 2 native-aot-deferred-ffn-grad 6 2 & pids+=("$!")
        screen 6 native-aot-deferred-priority-weight-grad 2 native-aot-deferred-ffn-grad 6 2 & pids+=("$!")
        ;;
    ffn-deferred-depth4)
        screen 4 native-aot-deferred-depth4-grad 2 native-aot-deferred-ffn-grad 4 2 & pids+=("$!")
        ;;
    reader-kv-deferred)
        screen 4 native-aot-reader-kv-serial 2 native-aot-deferred-ffn-grad 4 2 & pids+=("$!")
        screen 6 native-aot-reader-kv-async 2 native-aot-deferred-ffn-grad 4 2 & pids+=("$!")
        ;;
    reader-kv-fused)
        screen 2 native-aot-reader-kv-async-fused 2 native-aot-deferred-ffn-grad 6 2 & pids+=("$!")
        ;;
    reader-kv-fused-long)
        screen 2 native-aot-reader-kv-async-fused 2 native-aot-deferred-ffn-grad 32 8 & pids+=("$!")
        ;;
    reader-kv-wide-swiglu)
        screen 2 native-aot-reader-kv-async-fused-swiglu 2 native-aot-reader-kv-async-fused 6 2 & pids+=("$!")
        ;;
    reader-kv-reciprocal)
        require_idle_package 6 7
        screen 4 native-aot-reader-kv-async-fused-reciprocal 2 native-aot-reader-kv-async-fused 6 2 & pids+=("$!")
        ;;
    reader-kv-early)
        require_idle_package 4 5
        screen 6 native-aot-reader-kv-async-fused-early 2 native-aot-reader-kv-async-fused 6 2 & pids+=("$!")
        ;;
    reader-kv-writer-wait)
        require_idle_package 2 3
        control=native-aot-reader-kv-async-fused-vocab-ce4
        screen 0 "$control-writer-wait" 2 "$control" 8 3 & pids+=("$!")
        ;;
    reader-kv-side-window)
        require_idle_package 2 3
        require_idle_package 6 7
        control=native-aot-reader-kv-async-fused-vocab-ce4
        screen 0 "$control-side-first6" 2 "$control" 8 3 & pids+=("$!")
        screen 4 "$control-side-middle14" 2 "$control" 8 3 & pids+=("$!")
        ;;
    reader-residual-boundary)
        shape_probe 4 49152 residual_next_norm_probe residual-boundary 6 7 --emulate-precision-casts --matched-casts &
        pids+=("$!")
        require_idle_package 4 5
        screen 6 native-aot-reader-kv-async-fused-residual-merged 2 native-aot-reader-kv-async-fused-residual-separate 6 2 &
        pids+=("$!")
        ;;
    ffn-reuse-partial)
        require_idle_package 6 7
        screen 4 native-aot-reader-kv-async-fused-reuse-partial 2 native-aot-reader-kv-async-fused 6 2 &
        pids+=("$!")
        ;;
    vocab-storage-training)
        require_idle_package 6 7
        require_idle_package 4 5
        screen 4 native-aot-reader-kv-async-fused-vocab-staged 2 native-aot-reader-kv-async-fused 6 2 &
        pids+=("$!")
        screen 6 native-aot-reader-kv-async-fused-vocab-unit-scale 2 native-aot-reader-kv-async-fused 6 2 &
        pids+=("$!")
        ;;
    vocab-storage-combined)
        require_idle_package 4 5
        screen 6 native-aot-reader-kv-async-fused-vocab-staged-unit-scale 2 native-aot-reader-kv-async-fused 16 4 &
        pids+=("$!")
        ;;
    vocab-ce-unroll4)
        require_idle_package 6 7
        screen 4 native-aot-reader-kv-async-fused-vocab-ce4 2 native-aot-reader-kv-async-fused 6 2 &
        pids+=("$!")
        ;;
    vocab-ce-unroll4-long)
        require_idle_package 6 7
        screen 4 native-aot-reader-kv-async-fused-vocab-ce4 2 native-aot-reader-kv-async-fused 16 4 &
        pids+=("$!")
        ;;
    vocab-ce4-staged-long)
        require_idle_package 0 1
        screen 2 native-aot-reader-kv-async-fused-vocab-ce4-staged-unit-scale 2 native-aot-reader-kv-async-fused-vocab-ce4 16 4 &
        pids+=("$!")
        ;;
    vocab-ce4-matched-long)
        require_idle_package 0 1
        screen 2 native-aot-reader-kv-async-fused-vocab-ce4 2 native-aot-reader-kv-async-fused 32 8 &
        pids+=("$!")
        ;;
    vocab-deferred-weight)
        require_idle_package 2 3
        require_idle_package 0 1
        control=native-aot-reader-kv-async-fused-vocab-ce4
        screen 0 "$control-defer-weight1" 2 "$control" 6 2 & pids+=("$!")
        screen 2 "$control-defer-weight2" 2 "$control" 6 2 & pids+=("$!")
        ;;
    vocab-deferred-weight-long)
        require_idle_package 2 3
        control=native-aot-reader-kv-async-fused-vocab-ce4
        SEED=211 screen 0 "$control-defer-weight1" 2 "$control" 16 4 & pids+=("$!")
        ;;
    vocab-deferred-weight-matched)
        require_idle_package 0 1
        control=native-aot-reader-kv-async-fused-vocab-ce4
        screen 2 "$control-defer-weight1" 2 "$control" 32 8 & pids+=("$!")
        ;;
    vocab-early-deep)
        require_idle_package 6 7
        control=native-aot-reader-kv-async-fused-vocab-ce4
        screen 4 "$control-deep-first" 2 "$control" 8 3 & pids+=("$!")
        ;;
    mixed-gradient-training)
        require_idle_package 0 1
        screen 2 native-aot-reader-kv-async-fused-vocab-ce4-mixed-gradient 2 native-aot-reader-kv-async-fused-vocab-ce4 8 3 &
        pids+=("$!")
        ;;
    mixed-gradient-overlap)
        require_idle_package 2 3
        export ROCR_VISIBLE_DEVICES=0 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
        cd /media/PM4500/skipllm/diamondhill-perf
        export PYTHONPATH="$job/code:$PWD/code"
        for rows in 49152 32768; do
            timeout --kill-after=12s 120s "$py" -m vocab_accumulation_probe --rows "$rows" \
                --overlap-table "$table" --out "$job/mixed-gradient-overlap-$rows.json" > "$job/mixed-gradient-overlap-$rows.log" 2>&1
        done
        ;;
    mixed-gradient-operators)
        cd /media/PM4500/skipllm/diamondhill-perf
        run_mixed_gradient() (
            local hip=$1 group=$2 rc=0
            export ROCR_VISIBLE_DEVICES="$hip" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
            export PYTHONPATH="$job/code:$PWD/code"
            timeout --kill-after=12s 4m "$py" -m vocab_accumulation_probe \
                --training-shapes "$group" --out "$job/mixed-gradient-$group.json" || rc=$?
            printf '%s\n' "$rc" > "$job/hip$hip.exit"
            return "$rc"
        )
        require_idle_package 2 3
        require_idle_package 0 1
        run_mixed_gradient 0 ffn > "$job/hip0.log" 2>&1 & pids+=("$!")
        run_mixed_gradient 2 vocabulary > "$job/hip2.log" 2>&1 & pids+=("$!")
        ;;
    forward-buffer-reuse)
        require_idle_package 4 5
        screen 6 native-aot-reader-kv-async-fused-forward-reuse 2 native-aot-reader-kv-async-fused 8 3 &
        pids+=("$!")
        ;;
    guarded-backward-reuse)
        require_idle_package 4 5
        screen 6 native-aot-reader-kv-async-fused-guarded-reuse 2 native-aot-reader-kv-async-fused 8 3 &
        pids+=("$!")
        ;;
    reader-kv-ffn-common-stream)
        require_idle_package 6 7
        screen 4 native-aot-reader-kv-async-fused-common-stream 2 native-aot-reader-kv-async-fused 8 3 &
        pids+=("$!")
        ;;
    reader-kv-ffn-common-stream-long)
        require_idle_package 4 5
        screen 6 native-aot-reader-kv-async-fused-common-stream 2 native-aot-reader-kv-async-fused 16 4 &
        pids+=("$!")
        ;;
    ffn-weight-overlap-training)
        cd /media/PM4500/skipllm/diamondhill-perf
        "$py" - "$table" "$job/gate-up-dw670.csv" <<'PY'
import csv
import sys
from pathlib import Path

key = ["GemmTunableOp_BFloat16_NT", "nt_768_4096_49152_ld_768_4096_768"]
with Path(sys.argv[1]).open(newline="") as source:
    rows = list(csv.reader(source))
matches = [row for row in rows if row[:2] == key]
if len(matches) != 1 or matches[0][2] != "Gemm_Hipblaslt_337":
    raise ValueError("Expected exactly one incumbent 48-row Gate/Up weight GEMM")
matches[0][2] = "Gemm_Hipblaslt_670"
with Path(sys.argv[2]).open("w", newline="") as output:
    csv.writer(output, lineterminator="\n").writerows(rows)
PY
        export CANDIDATE_TUNING_TABLE="$job/gate-up-dw670.csv"
        require_idle_package 6 7
        require_idle_package 4 5
        screen 4 native-aot-reader-kv-async-fused-dw670 2 native-aot-reader-kv-async-fused 6 2 & pids+=("$!")
        screen 6 native-aot-reader-kv-async-fused-input-first 2 native-aot-reader-kv-async-fused 6 2 & pids+=("$!")
        ;;
    reader-bank-layout)
        source=code/upstream-aotriton-0112/tritonsrc
        shape_probe 4 49152 reader_bank_layout_probe attention-bank-layout 6 7 --source "$source" & pids+=("$!")
        shape_probe 6 32768 reader_bank_layout_probe attention-bank-layout 4 5 --source "$source" & pids+=("$!")
        ;;
    attention-shared-stats)
        patch --batch --output="$job/code/attention_wave64_stats_variant.py" \
            "$job/code/native_reader_wave64_attention.py" "$job/code/attention-shared-stats.patch"
        source=code/upstream-aotriton-0112/tritonsrc
        shape_probe 4 49152 attention_shared_stats_probe attention-shared-stats 6 7 --source "$source" & pids+=("$!")
        shape_probe 6 32768 attention_shared_stats_probe attention-shared-stats 4 5 --source "$source" & pids+=("$!")
        ;;
    qwen-fla-gva-grad)
        require_idle_package 0 1
        export ROCR_VISIBLE_DEVICES=2 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
        export PYTHONPATH="$job/code:/media/PM4500/skipllm/qwen35-reader-pilot/deps/fla-0.6.0"
        timeout --kill-after=12s 5m "$py" -m qwen_fla_gva_grad_probe \
            --out "$job/qwen-fla-gva-grad-hip2.json" > "$job/hip2.log" 2>&1
        ;;
    qwen-fla-paired-local)
        require_idle_package 2 3
        require_idle_package 0 1
        export PYTHONPATH="$job/code:/media/PM4500/skipllm/qwen35-reader-pilot/deps/fla-0.6.0"
        paired_local() (
            local hip=$1 suite=$2
            export ROCR_VISIBLE_DEVICES="$hip" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
            timeout --kill-after=12s 5m "$py" -m qwen_fla_paired_local_probe --suite "$suite" \
                --out "$job/qwen-fla-paired-local-$suite.json"
        )
        paired_local 0 math > "$job/hip0.log" 2>&1 & pids+=("$!")
        paired_local 2 long > "$job/hip2.log" 2>&1 & pids+=("$!")
        ;;
    qwen-fla-pullback|qwen-fla-pullback-sft)
        fla=/media/PM4500/skipllm/qwen35-reader-pilot/deps/fla-0.6.0
        require_idle_package 6 7
        require_idle_package 4 5
        options=()
        if [[ "$2" == qwen-fla-pullback-sft ]]; then options+=(--gdn-production-layout); fi
        gdn_pullback() (
            local hip=$1 phase=$2 rc=0
            export ROCR_VISIBLE_DEVICES="$hip" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
            export PYTHONPATH="$job/code:$fla:$PWD/code" TRITON_CACHE_DIR="$job/triton-$phase"
            timeout --kill-after=12s 8m "$py" -P "$job/code/qwen_fla_operators.py" \
                --gdn-pullback "$phase" "${options[@]}" --out "$job/qwen-fla-pullback-$phase.json" || rc=$?
            printf '%s\n' "$rc" > "$job/hip$hip.exit"
            return "$rc"
        )
        gdn_pullback 4 query-key > "$job/hip4.log" 2>&1 & pids+=("$!")
        gdn_pullback 6 wy > "$job/hip6.log" 2>&1 & pids+=("$!")
        ;;
    qwen-sft-embedding)
        require_idle_package 4 5
        cd /media/PM4500/skipllm/diamondhill-perf
        export ROCR_VISIBLE_DEVICES=6 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONPATH="$job/code:$PWD/code"
        rc=0
        timeout --kill-after=12s 4m "$py" -P -m qwen_sft_embedding_probe \
            --out "$job/qwen-sft-embedding.json" > "$job/hip6.log" 2>&1 || rc=$?
        printf '%s\n' "$rc" > "$job/hip6.exit"
        exit "$rc"
        ;;
    qwen-retained-state)
        require_idle_package 6 7
        export ROCR_VISIBLE_DEVICES=4 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
        fla=/media/PM4500/skipllm/qwen35-reader-pilot/deps/fla-0.6.0
        export PYTHONPATH="$job/code:$fla"
        timeout --kill-after=12s 240s "$py" -P -m qwen_fla_retained_state_verify \
            --out "$job/qwen-retained-state.json" > "$job/hip4.log" 2>&1
        ;;
    reader-kv-fused-serial)
        screen 4 native-aot-reader-kv-serial-fused 2 native-aot-deferred-ffn-grad 8 3 & pids+=("$!")
        ;;
    reader-kv-fused-trace)
        export TRACE_NATIVE_DIR="$job/timeline" TRACE_STEP=5 STEPS=6 WARMUP=3 RUN_PREFIX="$label-hip2"
        bash "$job/train.sh" 2 native-aot-reader-kv-async-fused > "$job/timeline.log" 2>&1
        PYTHONPATH="$job/code" "$py" - "$job/timeline/native-aot-reader-kv-async-fused" <<'PY' > "$job/fused-training-timeline.json"
import json
import sys
from pathlib import Path
from ffn_deferred_timeline import parse

report = parse(Path(sys.argv[1]), reader_kv=True)
if report['reader_kv']['all_calls'] != 429 or report['reader_kv']['side_calls'] != 231:
    raise ValueError('The complete shared Reader workload did not run')
print(json.dumps(report, indent=2, allow_nan=False))
PY
        ;;
    reader-kv-writer-wait-trace)
        require_idle_package 2 3
        if [[ ! -f "$job/after" ]]; then exit 2; fi
        read -r predecessor < "$job/after"
        source_report="$(dirname -- "$job")/$predecessor/hip0.json"
        python3 - "$source_report" <<'PY'
import json
from pathlib import Path
import sys

report = json.loads(Path(sys.argv[1]).read_text())
if not report["exact_in_all_pairs"] or len(report["pairs"]) != 2:
    raise SystemExit("The unprofiled Writer wait failed the numerical audit")
PY
        export TRACE_NATIVE_DIR="$job/timeline" TRACE_STEP=4 STEPS=5 WARMUP=3 RUN_PREFIX="$label-hip0"
        control=native-aot-reader-kv-async-fused-vocab-ce4
        bash "$job/train.sh" 0 "$control" "$control-writer-wait" > "$job/timeline.log" 2>&1
        PYTHONPATH="$job/code" "$py" - "$job/timeline" "$control" <<'PY' > "$job/reader-kv-writer-wait-timeline.json"
import json
import sys
from pathlib import Path
from ffn_deferred_timeline import parse

root, base = Path(sys.argv[1]), sys.argv[2]
report = {name: parse(root / mode, reader_kv=True, readers_per_bank=21)
          for name, mode in (("control", base), ("candidate", base + "-writer-wait"))}
for result in report.values():
    kv = result["reader_kv"]
    if (kv["all_calls"], kv["side_calls"], kv["terminal"]["bank_count"]) != (429, 231, 11):
        raise SystemExit("Unexpected Reader KV kernel counts")
print(json.dumps(report, indent=2, allow_nan=False))
PY
        ;;
    reader-kv-trace)
        export TRACE_NATIVE_DIR="$job/timeline" TRACE_STEP=4 STEPS=5 WARMUP=3 RUN_PREFIX="$label-hip6"
        bash "$job/train.sh" 6 native-aot-deferred-ffn-grad native-aot-reader-kv-async > "$job/timeline.log" 2>&1
        PYTHONPATH="$job/code" "$py" - "$job/timeline" <<'PY' > "$job/attention-kv-timeline.json"
import json
import sys
from pathlib import Path
from ffn_deferred_timeline import parse

root = Path(sys.argv[1])
control = parse(root / "native-aot-deferred-ffn-grad", reader_kv=True)
candidate = parse(root / "native-aot-reader-kv-async", reader_kv=True)
for version, side_calls in [(control, 0), (candidate, 231)]:
    if version["reader_kv"]["all_calls"] != 429 or version["reader_kv"]["side_calls"] != side_calls:
        raise ValueError("Unexpected distribution of the Reader KV kernels across streams")
print(json.dumps(dict(control=control, candidate=candidate), indent=2, allow_nan=False))
PY
        ;;
    ffn-deferred-attention-trace)
        export TRACE_NATIVE_DIR="$job/timeline" TRACE_STEP=4 STEPS=5 WARMUP=3 RUN_PREFIX="$label-hip2"
        bash "$job/train.sh" 2 native-aot-deferred-attention-grad > "$job/timeline.log" 2>&1
        PYTHONPATH="$job/code" "$py" - "$job/timeline/native-aot-deferred-attention-grad" <<'PY' > "$job/timeline.json"
import json
import sys
from pathlib import Path
from ffn_deferred_timeline import parse
report = parse(Path(sys.argv[1]))
if report["secondary_gemm_count"] != 726:
    raise ValueError("The expected weight gradients were not traced")
print(json.dumps(report, indent=2, allow_nan=False))
PY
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
    vocab-weight-overlap)
        ce_lib=runs/parity-vocab-fused-exact/libfused.so
        (
            for rows in 49152 32768; do
                shape_probe 6 "$rows" vocab_dual_projection_probe vocab-weight-overlap 4 5 \
                    --table "$table" --library "$ce_lib" --weight-overlap || exit "$?"
            done
        ) & pids+=("$!")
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
    attention-kv-concurrent)
        aot_lib=runs/parity-attention-layout-gcd6/liblayout.so
        shape_probe 4 49152 attention_kv_concurrent_probe attention-kv-concurrent 6 7 --library "$aot_lib" & pids+=("$!")
        shape_probe 6 32768 attention_kv_concurrent_probe attention-kv-concurrent 4 5 --library "$aot_lib" & pids+=("$!")
        ;;
    attention-kv-separate)
        aot_lib=runs/parity-attention-layout-gcd6/liblayout.so
        shape_probe 0 49152 attention_kv_separate_probe attention-kv-separate 2 3 --library "$aot_lib"
        shape_probe 0 32768 attention_kv_separate_probe attention-kv-separate 2 3 --library "$aot_lib"
        ;;
    rmsnorm-residual-dx)
        shape_probe 4 49152 rmsnorm_residual_dx_probe rmsnorm-residual-dx 6 7
        shape_probe 4 32768 rmsnorm_residual_dx_probe rmsnorm-residual-dx 6 7
        ;;
    rmsnorm-residual-dx-concurrent)
        shape_probe 4 49152 rmsnorm_residual_dx_probe rmsnorm-residual-dx-concurrent 6 7 --table "$table"
        shape_probe 4 32768 rmsnorm_residual_dx_probe rmsnorm-residual-dx-concurrent 6 7 --table "$table"
        ;;
    down-residual-epilogue)
        shape_probe 6 49152 down_residual_probe down-residual-epilogue 4 5 --table "$table"
        shape_probe 6 32768 down_residual_probe down-residual-epilogue 4 5 --table "$table"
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
