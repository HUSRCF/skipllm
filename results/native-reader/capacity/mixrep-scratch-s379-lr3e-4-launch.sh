#!/usr/bin/env bash
# Seed 379 scratch: the 3e-5 dynamic fine-tune never learned copying on the 21-layer path (template copied 0/512,
# copy CE 14.3 -> 7.0 over 12,000 steps; post-hoc mothers reached copy CE 0.16-2.0 by step 2048 at 3e-5).
# Run the 3e-4 ablation already scheduled for the seed-211 scratch chain, for all three arms:
#   GPU 2 fixed26, GPU 5 fixed36, GPU 6 dynamic -> ce-gain selector -> a separate final comparison whose candidates
#   add the 3e-4 runs for every arm (best of mother / 3e-5 / 3e-4 on dev held-out). The 3e-5 main file stays as is.
# GPU 7: (iii) seed 331 static26 scratch (statement-failed) restart from e1000, stable to e1200, anneal to e1240, ladders.
set -euo pipefail
cd /data/zhuoxu/hipfire/skipllm
PY=/data/zhuoxu/miniconda3/envs/aris-vllm/bin/python
CAP=results/native-reader/capacity
LOG=$CAP/logs
S=$CAP/d192-n40000-s379
M=$S/ffn1-split-fmt-mixrep
R=$S/report-dynamic-fmt-mixrep
PIDS=$LOG/mixrep-scratch-s379-lr3e-4.pids
: > "$PIDS"
ft() { echo "$PY -u native_reader_capacity_dynamic.py $1 --start 1040 --entities 40000 --fmt mixrep --seed 379 --recipe36 split --steps 12000 --lr 3e-4 --cuda-graphs > $LOG/mixrep-scratch-ft-$1-s379-lr3e-4.log 2>&1"; }
launch() {
  CUDA_VISIBLE_DEVICES=$1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 setsid nohup bash -c "$3" > "$LOG/$2.log" 2>&1 < /dev/null &
  echo "$!" >> "$PIDS"; echo "$2 gpu=$1 pid=$!"
}
run=$R/dynamic-from-e1040-lr0.0003-s12000-srcsplit-graph
final="$PY -u native_reader_capacity_mixrep_final.py --seed 379 --recipe36 split"
final="$final --fixed26 $M/static26/e1040.safetensors $R/fixed26-from-e1040-lr3e-05-s12000-graph $R/fixed26-from-e1040-lr0.0003-s12000-graph"
final="$final --fixed36 $M/full36/e1040.safetensors $R/fixed36-from-e1040-lr3e-05-s12000-srcsplit-graph $R/fixed36-from-e1040-lr0.0003-s12000-srcsplit-graph"
final="$final --dynamic $run --out $S/report-diagnostics/mixrep-scratch-final-heldout-with-lr3e-4.json > $LOG/mixrep-scratch-final-s379-with-lr3e-4.log 2>&1"
waits="until [ -f $R/fixed26-from-e1040-lr0.0003-s12000-graph/done.json ] && [ -f $R/fixed36-from-e1040-lr0.0003-s12000-srcsplit-graph/done.json ]; do sleep 30; done"
launch 2 mixrep-scratch-s379-lr3e-4-fixed26 "$(ft fixed26)"
launch 5 mixrep-scratch-s379-lr3e-4-fixed36 "$(ft fixed36)"
launch 6 mixrep-scratch-s379-lr3e-4-dynamic "$(ft dynamic) && $PY -u native_reader_capacity_selector.py $run --entities 40000 --fmt mixrep --seed 379 --recipe36 split --target ce-gain --short-fractions .75 .78 .79 .8 .81 .825 .84 > $LOG/mixrep-scratch-selector-s379-lr3e-4.log 2>&1 && $waits && $final"

S3=$CAP/d192-n40000-s331
out=$S3/ffn1-split-fmt-mixrep-restart-e1000-lr0.001-stable200/static26
iii="$PY -u native_reader_capacity_mixreport.py static26 split --seed 331 --from-scratch-run --start 1000 --stable 200 --lr 1e-3"
iii="$iii && $PY -u native_reader_capacity_ladder.py $out/ladder.json 331:static26:$out/e1240.safetensors"
iii="$iii && $PY -u native_reader_capacity_ladder.py $out/ladder-heldout.json 331:static26:$out/e1240.safetensors --heldout"
iii="$iii && $PY -u native_reader_capacity_ladder.py $S3/report-diagnostics/ladder-static26-extend-stable-heldout.json 331:static26:$out/e1100.safetensors 331:static26:$out/e1200.safetensors --heldout"
launch 7 mixrep-scratch-static26-split-s331-restart-e1000 "$iii"
