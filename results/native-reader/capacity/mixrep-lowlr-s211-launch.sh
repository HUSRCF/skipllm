#!/usr/bin/env bash
# Same as mixrep-lowlr-launch.sh for the seed-211 full36/split mother, which crossed at e1180
# (held-out k8_report 3018/3072). GPU 2: dynamic at 3e-5, then fixed36 at 3e-5.
set -euo pipefail
cd /data/zhuoxu/hipfire/skipllm
PY=/data/zhuoxu/miniconda3/envs/aris-vllm/bin/python
LOG=results/native-reader/capacity/logs
ft() { echo "$PY -u native_reader_capacity_dynamic.py $1 --start 1180 --entities 40000 --fmt multicopy-mixrep --seed 211 --recipe36 split --steps 12000 --lr 3e-5 --cuda-graphs > $LOG/mixrep-ft-$1-s211-split-lr3e-5.log 2>&1"; }
CUDA_VISIBLE_DEVICES=2 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 setsid nohup bash -c "$(ft dynamic) && $(ft fixed36)" \
  > "$LOG/mixrep-lowlr-s211-gpu2.log" 2>&1 < /dev/null &
echo "$!" | tee "$LOG/mixrep-lowlr-s211.pids"
