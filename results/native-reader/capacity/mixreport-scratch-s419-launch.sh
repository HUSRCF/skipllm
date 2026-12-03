#!/usr/bin/env bash
# Seed 419 replaces seed 331 in the formal scratch batch {211, 379, 419}. Symmetric gate: a seed enters the
# capacity comparison only if both depths read their memory in the statement layout (held-out k0 above chance);
# 331 static26 failed it (k0 5-10/4096 from e100 to e1040). Same recipe and chain as mixreport-scratch-pairs-launch.sh:
# scratch -> ladders -> 3e-5 fine-tunes -> ce-gain selector -> final held-out test comparison.
#   seed 419: static26 GPU 0, full36 GPU 1
set -euo pipefail
cd /data/zhuoxu/hipfire/skipllm
PY=/data/zhuoxu/miniconda3/envs/aris-vllm/bin/python
CAP=results/native-reader/capacity
LOG=$CAP/logs
PIDS=$LOG/mixreport-scratch-s419.pids
: > "$PIDS"
FR=".75 .78 .79 .8 .81 .825 .84"
ft() {  # arm seed
  echo "$PY -u native_reader_capacity_dynamic.py $1 --start 1040 --entities 40000 --fmt mixrep --seed $2 --recipe36 split --steps 12000 --lr 3e-5 --cuda-graphs > $LOG/mixrep-scratch-ft-$1-s$2-lr3e-5.log 2>&1"
}
tail_cmds() {  # arm seed: everything after the e1040 ladders
  local arm=$1 seed=$2
  local S=$CAP/d192-n40000-s$seed M=$CAP/d192-n40000-s$seed/ffn1-split-fmt-mixrep R=$CAP/d192-n40000-s$seed/report-dynamic-fmt-mixrep
  if [ "$arm" = static26 ]; then
    echo "$(ft fixed26 $seed)"
    return
  fi
  local run=$R/dynamic-from-e1040-lr3e-05-s12000-srcsplit-graph
  echo "$(ft fixed36 $seed) && $(ft dynamic $seed)"\
" && $PY -u native_reader_capacity_selector.py $run --entities 40000 --fmt mixrep --seed $seed --recipe36 split --target ce-gain --short-fractions $FR > $LOG/mixrep-scratch-selector-s$seed.log 2>&1"\
" && until [ -f $R/fixed26-from-e1040-lr3e-05-s12000-graph/done.json ]; do sleep 60; done"\
" && mkdir -p $S/report-diagnostics && $PY -u native_reader_capacity_mixrep_final.py --seed $seed --recipe36 split"\
" --fixed26 $M/static26/e1040.safetensors $R/fixed26-from-e1040-lr3e-05-s12000-graph"\
" --fixed36 $M/full36/e1040.safetensors $R/fixed36-from-e1040-lr3e-05-s12000-srcsplit-graph"\
" --dynamic $run --out $S/report-diagnostics/mixrep-scratch-final-heldout.json > $LOG/mixrep-scratch-final-s$seed.log 2>&1"
}
launch() {  # gpu name cmd
  CUDA_VISIBLE_DEVICES=$1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 setsid nohup bash -c "$3" \
    > "$LOG/$2.log" 2>&1 < /dev/null &
  echo "$!" >> "$PIDS"; echo "$2 gpu=$1 pid=$!"
}
scratch() {  # gpu arm seed
  local gpu=$1 arm=$2 seed=$3
  local out=$CAP/d192-n40000-s$seed/ffn1-split-fmt-mixrep/$arm
  local cmd="$PY -u native_reader_capacity_mixreport.py $arm split --seed $seed --scratch --stable 1000"
  for flag in "" "--heldout"; do
    cmd="$cmd && $PY -u native_reader_capacity_ladder.py $out/ladder${flag:+-heldout}.json $seed:$arm:$out/e1040.safetensors $flag"
  done
  launch "$gpu" "mixrep-scratch-$arm-split-s$seed" "$cmd && $(tail_cmds $arm $seed)"
}
scratch 0 static26 419
scratch 1 full36 419
