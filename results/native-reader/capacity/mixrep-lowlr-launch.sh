#!/usr/bin/env bash
# Low-LR report fine-tunes on mixrep mothers that already crossed the report cliff at e1180.
# The chained 3e-4 fine-tunes (mixreport-launch.sh) re-warm the LR and drop held-out exact reports
# (s147 fixed36: 256/256 at step 0 -> 73/256 at step 512; s211 fixed26: 141 -> 25). Same recipe,
# only the peak LR changes. Mid-training ended at 3e-5 (cosine to 10% of 3e-4).
#   GPU 0: s147 full36/ref dynamic at 3e-5, then 1e-4
#   GPU 5: s147 full36/ref fixed36 at 3e-5, then s211 static26/split fixed26 at 3e-5
set -euo pipefail
cd /data/zhuoxu/hipfire/skipllm
PY=/data/zhuoxu/miniconda3/envs/aris-vllm/bin/python
CAP=results/native-reader/capacity
LOG=$CAP/logs
PIDS=$LOG/mixrep-lowlr.pids
: > "$PIDS"
ft() {  # arm seed recipe lr
  echo "$PY -u native_reader_capacity_dynamic.py $1 --start 1180 --entities 40000 --fmt multicopy-mixrep --seed $2 --recipe36 $3 --steps 12000 --lr $4 --cuda-graphs > $LOG/mixrep-ft-$1-s$2-$3-lr$4.log 2>&1"
}
launch() {  # gpu cmd
  CUDA_VISIBLE_DEVICES=$1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 setsid nohup bash -c "$2" \
    > "$LOG/mixrep-lowlr-gpu$1.log" 2>&1 < /dev/null &
  echo "$!" >> "$PIDS"; echo "gpu=$1 pid=$!"
}
launch 0 "$(ft dynamic 147 ref 3e-5) && $(ft dynamic 147 ref 1e-4)"
launch 5 "$(ft fixed36 147 ref 3e-5) && $(ft fixed26 211 split 3e-5)"
