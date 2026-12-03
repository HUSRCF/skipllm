#!/usr/bin/env bash
# Directed CE-gain selectors on the 3e-5 dynamic runs (s147 ref, s211 split), then 3e-5 fine-tunes of the
# s283 full36/split mixrep mother once its e1180 ladders exist (written by mixreport-launch.sh).
#   GPU 0: selector s147, then wait for s283 e1180 -> dynamic 3e-5 -> selector s283 (waiters stopped 03:55, see mixrep-s283-lowlr-launch.sh)
#   GPU 2: selector s211, then wait for s283 e1180 -> fixed36 3e-5
set -euo pipefail
cd /data/zhuoxu/hipfire/skipllm
PY=/data/zhuoxu/miniconda3/envs/aris-vllm/bin/python
CAP=results/native-reader/capacity
LOG=$CAP/logs
PIDS=$LOG/mixrep-final-prep.pids
: > "$PIDS"
FR=".75 .78 .79 .8 .81 .825 .84"
sel() {  # seed recipe run
  echo "$PY -u native_reader_capacity_selector.py $3 --entities 40000 --fmt multicopy-mixrep --seed $1 --recipe36 $2 --target ce-gain --short-fractions $FR > $LOG/mixrep-selector-ce-gain-s$1-$(basename $3).log 2>&1"
}
ft() {  # arm
  echo "$PY -u native_reader_capacity_dynamic.py $1 --start 1180 --entities 40000 --fmt multicopy-mixrep --seed 283 --recipe36 split --steps 12000 --lr 3e-5 --cuda-graphs > $LOG/mixrep-ft-$1-s283-split-lr3e-5.log 2>&1"
}
wait283="until [ -f $CAP/d192-n40000-s283/ffn1-split-fmt-multicopy-mixrep/full36/ladder-heldout.json ]; do sleep 60; done"
R147=$CAP/d192-n40000-s147/report-dynamic-fmt-multicopy-mixrep/dynamic-from-e1180-lr3e-05-s12000-graph
R211=$CAP/d192-n40000-s211/report-dynamic-fmt-multicopy-mixrep/dynamic-from-e1180-lr3e-05-s12000-srcsplit-graph
R283=$CAP/d192-n40000-s283/report-dynamic-fmt-multicopy-mixrep/dynamic-from-e1180-lr3e-05-s12000-srcsplit-graph
launch() {  # gpu cmd
  CUDA_VISIBLE_DEVICES=$1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 setsid nohup bash -c "$2" \
    > "$LOG/mixrep-final-prep-gpu$1.log" 2>&1 < /dev/null &
  echo "$!" >> "$PIDS"; echo "gpu=$1 pid=$!"
}
launch 0 "$(sel 147 ref $R147); $wait283 && $(ft dynamic) && $(sel 283 split $R283)"
launch 2 "$(sel 211 split $R211); $wait283 && $(ft fixed36)"
