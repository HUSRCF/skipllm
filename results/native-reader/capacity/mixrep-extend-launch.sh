#!/usr/bin/env bash
# static26 mothers still below the report cliff at e1180 (s147, s283): restart from the mixrep e1140
# weights (fresh AdamW, LR 3e-4) and extend the stable phase.
#   stable100: stable to e1240, cosine to 10% by e1280 -> ladders -> fixed26 fine-tune at 3e-5
#   stable50 : early check, stable to e1190, cosine to e1230 -> held-out ladder only
# GPU 1: s147 stable100, GPU 3: s283 stable100, GPU 5: both stable50 runs.
set -euo pipefail
cd /data/zhuoxu/hipfire/skipllm
PY=/data/zhuoxu/miniconda3/envs/aris-vllm/bin/python
CAP=results/native-reader/capacity
LOG=$CAP/logs
PIDS=$LOG/mixrep-extend.pids
: > "$PIDS"
chain() {  # gpu seed stable finetune(yes|no)
  local gpu=$1 seed=$2 stable=$3 ft=$4
  local tag=-restart-e1140-lr0.0003-stable$stable end=$((1140+stable+40))
  local out=$CAP/d192-n40000-s$seed/ffn1-split-fmt-multicopy-mixrep$tag/static26
  local cmd="$PY -u native_reader_capacity_mixreport.py static26 split --seed $seed --from-mixrep --start 1140 --stable $stable"
  local flags=("--heldout"); [ "$ft" = yes ] && flags=("" "--heldout")
  for flag in "${flags[@]}"; do
    cmd="$cmd && $PY -u native_reader_capacity_ladder.py $out/ladder${flag:+-heldout}.json $seed:static26:$out/e$end.safetensors $flag"
  done
  if [ "$ft" = yes ]; then
    cmd="$cmd && $PY -u native_reader_capacity_dynamic.py fixed26 --start $end --entities 40000 --fmt multicopy-mixrep --mother-tag=$tag --seed $seed --steps 12000 --lr 3e-5 --cuda-graphs > $LOG/mixrep-ft-fixed26-s$seed-split$tag-lr3e-5.log 2>&1"
  fi
  CUDA_VISIBLE_DEVICES=$gpu OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 setsid nohup bash -c "$cmd" \
    > "$LOG/mixrep-static26-split-s$seed$tag.log" 2>&1 < /dev/null &
  echo "$!" >> "$PIDS"; echo "seed=$seed stable=$stable gpu=$gpu pid=$!"
}
chain 1 147 100 yes
chain 3 283 100 yes
chain 5 147 50 no
chain 5 283 50 no
