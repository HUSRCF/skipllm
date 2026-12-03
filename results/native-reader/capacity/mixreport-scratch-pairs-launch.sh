#!/usr/bin/env bash
# Formal protocol for new seeds: mixed-report pre-training from scratch (12.8 Mbit, split recipe for both
# depths, same fact table and data order per seed, WSD LR 1e-3 to e1000, cosine to 10% by e1040).
# Each chain: scratch -> pool and held-out ladders at e1040 -> 3e-5 report fine-tunes (12,000 steps).
# The full36 chain then runs the ce-gain selector and, once the paired static26 fine-tune is done, the final
# held-out test comparison (dev-picked static opponents among mother e1040 and its 3e-5 fine-tune).
#   seed 331: static26 GPU 0, full36 GPU 1        seed 379: static26 GPU 2, full36 GPU 5
# Seed 211 (mixreport-scratch-s211-launch.sh, 3e-4 fine-tunes kept as the ablation) gets the same 3e-5
# fine-tunes here: static26 on GPU 4, full36 on GPU 7, each started after its e1040 held-out ladder exists.
set -euo pipefail
cd /data/zhuoxu/hipfire/skipllm
PY=/data/zhuoxu/miniconda3/envs/aris-vllm/bin/python
CAP=results/native-reader/capacity
LOG=$CAP/logs
PIDS=$LOG/mixreport-scratch-pairs.pids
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
scratch 0 static26 331
scratch 1 full36 331
scratch 2 static26 379
scratch 5 full36 379
for arm in static26 full36; do
  gpu=$([ $arm = static26 ] && echo 4 || echo 7)
  ladder=$CAP/d192-n40000-s211/ffn1-split-fmt-mixrep/$arm/ladder-heldout.json
  launch "$gpu" "mixrep-scratch-lowlr-$arm-s211" "until [ -f $ladder ]; do sleep 120; done; sleep 30; $(tail_cmds $arm 211)"
done
