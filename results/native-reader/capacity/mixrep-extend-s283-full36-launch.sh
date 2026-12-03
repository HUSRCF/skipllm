#!/usr/bin/env bash
# s283 full36/split stayed below the cliff at e1180 (held-out k8_report 2/3072, statement k0 6/4096).
# Same extension as mixrep-extend-launch.sh: restart from mixrep e1140, stable to e1240, cosine to e1280,
# ladders, then fixed36 and dynamic fine-tunes at 3e-5 and the ce-gain selector. GPU 4.
set -euo pipefail
cd /data/zhuoxu/hipfire/skipllm
PY=/data/zhuoxu/miniconda3/envs/aris-vllm/bin/python
CAP=results/native-reader/capacity
LOG=$CAP/logs
tag=-restart-e1140-lr0.0003-stable100
out=$CAP/d192-n40000-s283/ffn1-split-fmt-multicopy-mixrep$tag/full36
ft() { echo "$PY -u native_reader_capacity_dynamic.py $1 --start 1280 --entities 40000 --fmt multicopy-mixrep --mother-tag=$tag --seed 283 --recipe36 split --steps 12000 --lr 3e-5 --cuda-graphs > $LOG/mixrep-ft-$1-s283-split$tag-lr3e-5.log 2>&1"; }
run=$CAP/d192-n40000-s283/report-dynamic-fmt-multicopy-mixrep$tag/dynamic-from-e1280-lr3e-05-s12000-srcsplit-graph
cmd="$PY -u native_reader_capacity_mixreport.py full36 split --seed 283 --from-mixrep --start 1140 --stable 100"
cmd="$cmd && $PY -u native_reader_capacity_ladder.py $out/ladder.json 283:full36:$out/e1280.safetensors"
cmd="$cmd && $PY -u native_reader_capacity_ladder.py $out/ladder-heldout.json 283:full36:$out/e1280.safetensors --heldout"
cmd="$cmd && $(ft fixed36) && $(ft dynamic)"
cmd="$cmd && $PY -u native_reader_capacity_selector.py $run --entities 40000 --fmt multicopy-mixrep --seed 283 --recipe36 split --target ce-gain --short-fractions .75 .78 .79 .8 .81 .825 .84 > $LOG/mixrep-selector-ce-gain-s283$tag.log 2>&1"
CUDA_VISIBLE_DEVICES=4 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 setsid nohup bash -c "$cmd" \
  > "$LOG/mixrep-full36-split-s283$tag.log" 2>&1 < /dev/null &
echo "$!" | tee "$LOG/mixrep-extend-s283-full36.pids"
