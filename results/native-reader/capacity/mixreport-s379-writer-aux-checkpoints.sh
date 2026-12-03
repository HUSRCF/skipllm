#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "$0")/../../.."

python_bin=${SKIPLLM_PYTHON:-/data/zhuoxu/miniconda3/envs/aris-vllm/bin/python}
base=results/native-reader/capacity/d192-n40000-s379
control=$base/ffn1-split-fmt-mixrep/full36
diagnostics=$base/report-diagnostics
branches=(h18-copy-exit0.25 h18-role0.1)
if (( $# )); then branches=("$@"); fi
exposures=(0200 0400 0600 1040)

available_gpu() {
    nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader,nounits |
        awk -F, '$1 >= 3 && $2 <= 128 && $3 == 0 && !found {print $1; found=1}'
}

probe_checkpoint() {
    local checkpoint=$1 scan=$2 ladder=$3 gpu
    if [[ -s $scan && -s $ladder ]]; then return; fi
    until gpu=$(available_gpu) && [[ -n $gpu ]]; do sleep 30; done
    if [[ ! -s $scan ]]; then
        CUDA_VISIBLE_DEVICES=$gpu "$python_bin" -u native_reader_capacity_route_scan.py \
            "$checkpoint" --seed 379 --last-layer 33 --out "$scan"
    fi
    if [[ ! -s $ladder ]]; then
        CUDA_VISIBLE_DEVICES=$gpu "$python_bin" -u native_reader_capacity_ladder.py \
            "$ladder" "379:full36:$checkpoint" --heldout
    fi
}

while true; do
    pending=0
    for exposure in "${exposures[@]}"; do
        for branch in "${branches[@]}"; do
            run=$base/ffn1-split-fmt-mixrep-$branch/full36
            check=$run/anchor-check-e$exposure.json
            if [[ -s $check ]]; then continue; fi
            pending=1
            if [[ ! -s $run/e$exposure.safetensors ]]; then continue; fi
            control_scan=$diagnostics/route-layer-scan-e$exposure.json
            control_ladder=$diagnostics/ladder-e$exposure-heldout.json
            if [[ $exposure == 1040 ]]; then control_ladder=$control/ladder-heldout.json; fi
            probe_checkpoint "$control/e$exposure.safetensors" "$control_scan" "$control_ladder"
            scan=$run/route-layer-scan-e$exposure.json
            ladder=$run/ladder-e$exposure-heldout.json
            probe_checkpoint "$run/e$exposure.safetensors" "$scan" "$ladder"
            "$python_bin" - "$exposure" "$check" "$control/curve.jsonl" "$control_scan" "$control_ladder" \
                "$run/curve.jsonl" "$scan" "$ladder" <<'PY'
from json import loads
from pathlib import Path
import sys

from native_reader_pointer import write_json

exposure = int(sys.argv[1])
out = Path(sys.argv[2])


def read(curve_path, scan_path, ladder_path):
    rows = [loads(line) for line in Path(curve_path).read_text().splitlines()]
    curve = next(row for row in rows if row['exposure'] == exposure)
    scan = loads(Path(scan_path).read_text())
    ladder = next(iter(loads(Path(ladder_path).read_text())['results'].values()))
    return dict(h18_auc=scan['probes']['h18']['auc'], z18_auc=scan['probes']['z18']['auc'],
                k0=ladder['k0_blank'], k8=ladder['k8_report'], drill=curve['dev']['single'],
                writer_updates=curve.get('writer_updates', 0), scan=scan_path, ladder=ladder_path)


baseline, variant = read(*sys.argv[3:6]), read(*sys.argv[6:9])
base_bits = baseline['drill']['recovered_bits']
relative_delta = variant['drill']['recovered_bits'] / base_bits - 1 if base_bits > 0 else None
data = dict(exposure=exposure, baseline=baseline, variant=variant,
            h18_meets_auc=variant['h18_auc'] >= .99, z18_meets_auc=variant['z18_auc'] >= .99,
            relative_drill_delta=relative_delta,
            drill_within_two_percent=relative_delta >= -.02 if relative_delta is not None else None)
write_json(out, data)
print(out, 'h18', variant['h18_auc'], 'z18', variant['z18_auc'], 'DRILL delta', relative_delta, flush=True)
PY
        done
    done
    if (( ! pending )); then break; fi
    sleep 30
done

for branch in "${branches[@]}"; do
    run=$base/ffn1-split-fmt-mixrep-$branch/full36
    if ! "$python_bin" - "$run/anchor-check-e1040.json" <<'PY'
import json
import math
from pathlib import Path
import sys

data = json.loads(Path(sys.argv[1]).read_text())
gate = (data['h18_meets_auc'], data['z18_meets_auc'], data['drill_within_two_percent'],
        data['variant']['k0']['ce'] < math.log(1024))
print(sys.argv[1], 'downstream gate', gate, flush=True)
sys.exit(0 if all(gate) else 1)
PY
    then continue; fi

    fixed26=$base/report-dynamic-fmt-mixrep/fixed26-from-e1040-lr3e-05-s12000-graph
    static26=$base/ffn1-split-fmt-mixrep/static26/e1040.safetensors
    full36=$run/e1040.safetensors
    for lr in 3e-05 0.0001; do
        dynamic=$base/report-dynamic-fmt-mixrep-$branch/dynamic-from-e1040-lr$lr-s12000-srcsplit-graph
        final=$dynamic/final-heldout.json
        until gpu=$(available_gpu) && [[ -n $gpu ]]; do sleep 30; done
        export CUDA_VISIBLE_DEVICES=$gpu
        if [[ ! -s $dynamic/done.json ]]; then
            "$python_bin" -u native_reader_capacity_dynamic.py dynamic --start 1040 --entities 40000 \
                --fmt mixrep --seed 379 --recipe36 split --mother-tag="-$branch" --steps 12000 --lr "$lr" --cuda-graphs
        fi
        if [[ ! -s $dynamic/selector-ce-gain/report.json ]]; then
            "$python_bin" -u native_reader_capacity_selector.py "$dynamic" --entities 40000 --fmt mixrep \
                --seed 379 --recipe36 split --target ce-gain --short-fractions .75 .78 .79 .8 .81 .825 .84 --dev-only
        fi
        if [[ ! -s $final ]]; then
            "$python_bin" -u native_reader_capacity_mixrep_final.py --seed 379 --recipe36 split \
                --fixed26 "$static26" "$fixed26" --fixed36 "$full36" --dynamic "$dynamic" --out "$final"
        fi
        if [[ ! -s $dynamic/timing-test-b1-4090.json ]]; then
            pick=$("$python_bin" -c 'import json,sys; print(json.load(open(sys.argv[1]))["static"]["fixed26"]["pick"])' "$final")
            "$python_bin" -u native_reader_capacity_timing.py narrow --fixed26 "$pick" --fixed36 "$full36" \
                --dynamic "$dynamic" --selector-target ce-gain --entities 40000 --seed 379 \
                --out "$dynamic/timing-test-b1-4090.json"
        fi
    done
done
