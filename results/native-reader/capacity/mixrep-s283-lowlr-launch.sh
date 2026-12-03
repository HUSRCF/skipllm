#!/usr/bin/env bash
# Replaces the s283 waiters of mixrep-final-prep-launch.sh (stopped at 03:55 because another user started a
# batch-1 latency benchmark on GPUs 0 and 2). Waits for the s283 full36/split e1180 ladders, then
#   GPU 1: dynamic 3e-5 -> ce-gain selector,  GPU 3: fixed36 3e-5
set -euo pipefail
cd /data/zhuoxu/hipfire/skipllm
PY=/data/zhuoxu/miniconda3/envs/aris-vllm/bin/python
CAP=results/native-reader/capacity
LOG=$CAP/logs
PIDS=$LOG/mixrep-s283-lowlr.pids
: > "$PIDS"
ft() { echo "$PY -u native_reader_capacity_dynamic.py $1 --start 1180 --entities 40000 --fmt multicopy-mixrep --seed 283 --recipe36 split --steps 12000 --lr 3e-5 --cuda-graphs > $LOG/mixrep-ft-$1-s283-split-lr3e-5.log 2>&1"; }
R283=$CAP/d192-n40000-s283/report-dynamic-fmt-multicopy-mixrep/dynamic-from-e1180-lr3e-05-s12000-srcsplit-graph
sel="$PY -u native_reader_capacity_selector.py $R283 --entities 40000 --fmt multicopy-mixrep --seed 283 --recipe36 split --target ce-gain --short-fractions .75 .78 .79 .8 .81 .825 .84 > $LOG/mixrep-selector-ce-gain-s283-$(basename $R283).log 2>&1"
wait283="until [ -f $CAP/d192-n40000-s283/ffn1-split-fmt-multicopy-mixrep/full36/ladder-heldout.json ]; do sleep 60; done"
launch() {
  CUDA_VISIBLE_DEVICES=$1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 setsid nohup bash -c "$2" \
    > "$LOG/mixrep-s283-lowlr-gpu$1.log" 2>&1 < /dev/null &
  echo "$!" >> "$PIDS"; echo "gpu=$1 pid=$!"
}
launch 1 "$wait283 && $(ft dynamic) && $sel"
launch 3 "$wait283 && $(ft fixed36)"
