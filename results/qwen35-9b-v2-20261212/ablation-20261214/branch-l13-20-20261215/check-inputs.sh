#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"; root=$PWD
base=$(realpath ../../registered-optimized)
sha256sum -c --strict --quiet RUN.SHA256
(cd code; sha256sum --strict --quiet -c SHA256SUMS)
(cd checkpoint-io-retry; sha256sum --strict --quiet -c SHA256SUMS)
(cd "$base"; sha256sum --strict --quiet -c "$root/DATA.SHA256")
(cd /media/PM4500/skipllm/models/Qwen3.5-9B; sha256sum --strict --quiet -c "$root/MODEL.SHA256")
echo '09880223e2f8899063fe8ed71ec43c4982ab62d3dae71a8a2cfe157878b78e89  /media/PM4500/skipllm/results/qwen35-9b-native-probe-20261206/dp4-sft-gemm-20261206i/scan/tuned.csv'|sha256sum --strict --quiet -c -
echo "$(date -Is) model, original schedule, supervision, replay, GEMM, recovery and code checks passed"
