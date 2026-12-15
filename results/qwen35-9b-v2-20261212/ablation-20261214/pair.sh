#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
phase=${1:?phase}
exec 7>pair.lock
flock -n 7
date -Is
(cd ../registered-optimized && sha256sum -c --strict --quiet ../ablation-20261214/sealed-inputs.SHA256)
if [[ "$phase" == train ]];then python3 -I gate.py;fi
# Pin compute to the requested NUMA node; prefer its memory, with fallback for the two pinned offload pools.
numactl --cpunodebind=1 --preferred=1 bash training.sh tail1 "$phase" dp4 &
a=$!
numactl --cpunodebind=1 --preferred=1 bash training.sh short "$phase" dp4 &
b=$!
sa=0;sb=0
wait "$a" || sa=$?
wait "$b" || sb=$?
echo "$phase ended: tail1 $sa short $sb"
date -Is
((sa==0 && sb==0))
