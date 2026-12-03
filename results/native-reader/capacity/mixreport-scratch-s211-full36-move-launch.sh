#!/usr/bin/env bash
# Seed 211 scratch full36 moved from GPU 7 (shared with the 25.6 Mbit full36 run, 30 s/exposure) to GPU 4.
# The old chain (mixreport-scratch-s211-launch.sh, pid 11110) and the 3e-5 waiter (mixreport-scratch-pairs-
# launch.sh, pid 226678) were stopped at 07:25 at exposure 506; training resumes from resume.pt (e500,
# optimizer state included; batches are a function of seed and exposure).
# Order: resume to e1040 -> pool/held-out ladders -> 3e-5 main line (fixed36, dynamic, ce-gain selector, final
# held-out test comparison against the scratch fixed26 candidates) -> 3e-4 fixed36/dynamic ablation.
set -euo pipefail
cd /data/zhuoxu/hipfire/skipllm
PY=/data/zhuoxu/miniconda3/envs/aris-vllm/bin/python
CAP=results/native-reader/capacity
LOG=$CAP/logs
S=$CAP/d192-n40000-s211
M=$S/ffn1-split-fmt-mixrep
R=$S/report-dynamic-fmt-mixrep
out=$M/full36
ft() {  # arm lr log
  echo "$PY -u native_reader_capacity_dynamic.py $1 --start 1040 --entities 40000 --fmt mixrep --seed 211 --recipe36 split --steps 12000 --lr $2 --cuda-graphs > $LOG/$3 2>&1"
}
run=$R/dynamic-from-e1040-lr3e-05-s12000-srcsplit-graph
cmd="$PY -u native_reader_capacity_mixreport.py full36 split --seed 211 --scratch --stable 1000"
cmd="$cmd && $PY -u native_reader_capacity_ladder.py $out/ladder.json 211:full36:$out/e1040.safetensors"
cmd="$cmd && $PY -u native_reader_capacity_ladder.py $out/ladder-heldout.json 211:full36:$out/e1040.safetensors --heldout"
cmd="$cmd && $(ft fixed36 3e-5 mixrep-scratch-ft-fixed36-s211-lr3e-5.log) && $(ft dynamic 3e-5 mixrep-scratch-ft-dynamic-s211-lr3e-5.log)"
cmd="$cmd && $PY -u native_reader_capacity_selector.py $run --entities 40000 --fmt mixrep --seed 211 --recipe36 split --target ce-gain --short-fractions .75 .78 .79 .8 .81 .825 .84 > $LOG/mixrep-scratch-selector-s211.log 2>&1"
cmd="$cmd && mkdir -p $S/report-diagnostics && $PY -u native_reader_capacity_mixrep_final.py --seed 211 --recipe36 split"
cmd="$cmd --fixed26 $M/static26/e1040.safetensors $R/fixed26-from-e1040-lr3e-05-s12000-graph $R/fixed26-from-e1040-lr0.0003-s12000-graph"
cmd="$cmd --fixed36 $out/e1040.safetensors $R/fixed36-from-e1040-lr3e-05-s12000-srcsplit-graph"
cmd="$cmd --dynamic $run --out $S/report-diagnostics/mixrep-scratch-final-heldout.json > $LOG/mixrep-scratch-final-s211.log 2>&1"
cmd="$cmd && $(ft fixed36 3e-4 mixrep-scratch-ft-fixed36-s211.log) && $(ft dynamic 3e-4 mixrep-scratch-ft-dynamic-s211.log)"
CUDA_VISIBLE_DEVICES=4 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 setsid nohup bash -c "$cmd" \
  >> "$LOG/mixrep-scratch-full36-split-s211.log" 2>&1 < /dev/null &
echo "$!" | tee "$LOG/mixreport-scratch-s211-full36-move.pid"
