#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
trap 'status=$?; printf "%s\n" "$status" > overall-tune' EXIT
root=/media/PM4500/skipllm
base=$root/results/qwen35-9b-native-probe-20261206
python_bin=/home/pc/anaconda3/envs/gemma4-cpu/bin/python
scan_code=$base/dp4-sft-extra-gemm-20261207s
previous=$base/dp4-sft-gemm-20261206i/scan/tuned.csv
export PYTHONPATH="$PWD:$base/code:$scan_code:$root/diamondhill-perf/code:$root"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false PYTHONFAULTHANDLER=1

while [[ ! -s overall-trace ]] && kill -0 "$(cat trace.pid)" 2>/dev/null; do
  sleep 8
done
[[ $(cat overall-trace) == 0 && $(cat replay-trace.exit) == 0 ]]
cp "$previous" base-table.csv
printf '%s Scanning long replay GEMM shapes\n' "$(date -u +%FT%TZ)"
"$python_bin" -u scan_gemm.py --out scan --trace-run replay-trace --top-shapes 64 \
  --merge-table base-table.csv --scanner "$scan_code/sft-gemm-scan.py" >scan.log 2>&1
if [[ -s scan/tuned.csv ]]; then
  COMPACT_REPLAY_LOSS=1 bash run_context.sh 4096 4096 tuned 9 \
    --max-steps 6 --benchmark-warmup 2 --retain-replay-vocab-rows 4096 --gemm-table "$PWD/scan/tuned.csv"
  COMPACT_REPLAY_LOSS=1 bash run_context.sh 4096 4096 reference 9 \
    --max-steps 6 --benchmark-warmup 2 --retain-replay-vocab-rows 4096
fi
