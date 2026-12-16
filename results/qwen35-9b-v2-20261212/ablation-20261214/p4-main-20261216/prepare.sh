#!/bin/bash
set -euo pipefail
ulimit -c 0
cd "$(dirname "$0")"
umask 077
here=$PWD
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTHONDONTWRITEBYTECODE=1
shared=/media/PM4500/skipllm
export PYTHONPATH="$PWD/code:$shared/results/qwen35-9b-native-probe-20261206/code:$shared/qwen35-reader-pilot/deps/fla-0.6.0:$shared"
sha256sum --strict --quiet -c PATCH.SHA256
(cd code && sha256sum --strict --quiet -c SHA256SUMS)
(cd ../../registered-optimized && sha256sum --strict --quiet -c "$here"/DATA.SHA256)
python3 -I -S -B hwpoison14/check-host-14.py --events-only
/home/pc/anaconda3/envs/gemma4-cpu/bin/python -B -u prepare.py
sha256sum schedule.json schedule-check.json data/* > TRAIN.SHA256
sha256sum --quiet --strict -c TRAIN.SHA256
python3 -I -S -B hwpoison14/check-host-14.py --events-only
