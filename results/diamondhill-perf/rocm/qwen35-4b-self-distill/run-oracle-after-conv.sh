#!/usr/bin/env bash
set -euo pipefail

cd -- "$(dirname -- "$0")"
trap 'rc=$?; printf "%s\n" "$rc" > queue-exit' EXIT
predecessor=$1
pid=$2

printf 'Waiting for DP4 job %s (%s)\n' "$predecessor" "$pid"
while [[ "$(readlink "/proc/$pid/cwd" 2>/dev/null || true)" == "$predecessor" ]]; do
    sleep 15
done
if [[ -f "$predecessor/finished" ]]; then
    printf 'Predecessor exit: %s\n' "$(cat "$predecessor/finished")"
fi

bash sft-pair.sh 4 oracle-kl-audit
SFT_PAIR_STEPS=12 SFT_PAIR_WARMUP=3 bash sft-pair.sh 4,5,6,7 oracle-kl
