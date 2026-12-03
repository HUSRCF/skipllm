#!/usr/bin/env bash
# The chained fine-tunes in mixrep-extend-launch.sh and mixrep-extend-s283-full36-launch.sh passed
# "--mother-tag -restart-..." without "=", which argparse rejects as a missing value. Rerun them here.
#   GPU 1: s147 fixed26 3e-5 (e1280), GPU 3: s283 fixed26 3e-5 (e1280)
#   GPU 3 afterwards: wait for the s283 full36 extension ladders -> fixed36 3e-5, dynamic 3e-5, selector
set -euo pipefail
cd /data/zhuoxu/hipfire/skipllm
PY=/data/zhuoxu/miniconda3/envs/aris-vllm/bin/python
CAP=results/native-reader/capacity
LOG=$CAP/logs
tag=-restart-e1140-lr0.0003-stable100
PIDS=$LOG/mixrep-extend-ft-fix.pids
: > "$PIDS"
ft() {  # arm seed recipe36
  echo "$PY -u native_reader_capacity_dynamic.py $1 --start 1280 --entities 40000 --fmt multicopy-mixrep --mother-tag=$tag --seed $2 --recipe36 $3 --steps 12000 --lr 3e-5 --cuda-graphs > $LOG/mixrep-ft-$1-s$2-split$tag-lr3e-5.log 2>&1"
}
run=$CAP/d192-n40000-s283/report-dynamic-fmt-multicopy-mixrep$tag/dynamic-from-e1280-lr3e-05-s12000-srcsplit-graph
sel="$PY -u native_reader_capacity_selector.py $run --entities 40000 --fmt multicopy-mixrep --seed 283 --recipe36 split --target ce-gain --short-fractions .75 .78 .79 .8 .81 .825 .84 > $LOG/mixrep-selector-ce-gain-s283$tag.log 2>&1"
wait_full36="until [ -f $CAP/d192-n40000-s283/ffn1-split-fmt-multicopy-mixrep$tag/full36/ladder-heldout.json ]; do sleep 60; done; sleep 30"
launch() {
  CUDA_VISIBLE_DEVICES=$1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 setsid nohup bash -c "$2" \
    > "$LOG/mixrep-extend-ft-fix-gpu$1.log" 2>&1 < /dev/null &
  echo "$!" >> "$PIDS"; echo "gpu=$1 pid=$!"
}
launch 1 "$(ft fixed26 147 ref)"
launch 3 "$(ft fixed26 283 split) && $wait_full36 && $(ft fixed36 283 split) && $(ft dynamic 283 split) && $sel"
