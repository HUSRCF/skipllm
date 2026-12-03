#!/usr/bin/env bash
# Hedge for the hardest seed: mixed-report pre-training from scratch (12.8 Mbit, seed 211, split recipe for
# both depths, WSD 1000 -> anneal 1040), then held-out/pool ladders and plain report fine-tunes.
#   static26 on GPU 4 (shares with the 211 full36/ref mid-training ladder run), full36 on GPU 7 (shares with
#   the 25.6 Mbit full36 run).
set -euo pipefail
cd /data/zhuoxu/hipfire/skipllm
PY=/data/zhuoxu/miniconda3/envs/aris-vllm/bin/python
CAP=results/native-reader/capacity
LOG=$CAP/logs
PIDS=$LOG/mixreport-scratch-s211.pids
: > "$PIDS"
chain() {  # gpu arm finetunes...
  local gpu=$1 arm=$2; shift 2
  local out=$CAP/d192-n40000-s211/ffn1-split-fmt-mixrep/$arm
  local cmd="$PY -u native_reader_capacity_mixreport.py $arm split --seed 211 --scratch --stable 1000"
  for flag in "" "--heldout"; do
    cmd="$cmd && $PY -u native_reader_capacity_ladder.py $out/ladder${flag:+-heldout}.json 211:$arm:$out/e1040.safetensors $flag"
  done
  for ft in "$@"; do
    cmd="$cmd && $PY -u native_reader_capacity_dynamic.py $ft --start 1040 --entities 40000 --fmt mixrep --seed 211 --recipe36 split --steps 12000 --lr 3e-4 --cuda-graphs > $LOG/mixrep-scratch-ft-$ft-s211.log 2>&1"
  done
  CUDA_VISIBLE_DEVICES=$gpu OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 setsid nohup bash -c "$cmd" \
    > "$LOG/mixrep-scratch-$arm-split-s211.log" 2>&1 < /dev/null &
  echo "$!" >> "$PIDS"; echo "scratch $arm seed=211 gpu=$gpu pid=$! finetunes: $*"
}
chain 4 static26 fixed26
chain 7 full36 fixed36 dynamic
