#!/usr/bin/env bash
# Seed 211 full36/ref: statement-failed mother (e1180 held-out k0 6/4096, k8_report 4/3072). Same extension
# as the s283 full36/split diagnostic: restart from mixrep e1140 (fresh AdamW, 3e-4), stable to e1240, cosine
# to 10% by e1280. Then held-out ladders at e1200, e1240, e1280, the pool ladder at e1280, and only if the
# held-out k8_report CE at e1280 is <= 3.0, a fixed36 3e-5 fine-tune (12,000 steps) for free-generation scores.
# GPU 3.
set -euo pipefail
cd /data/zhuoxu/hipfire/skipllm
PY=/data/zhuoxu/miniconda3/envs/aris-vllm/bin/python
CAP=results/native-reader/capacity
LOG=$CAP/logs
tag=-restart-e1140-lr0.0003-stable100
out=$CAP/d192-n40000-s211/ffn1-ref-fmt-multicopy-mixrep$tag/full36
$PY -u native_reader_capacity_mixreport.py full36 ref --seed 211 --from-mixrep --start 1140 --stable 100
$PY -u native_reader_capacity_ladder.py $out/ladder.json 211:full36:$out/e1280.safetensors
$PY -u native_reader_capacity_ladder.py $out/ladder-heldout.json 211:full36:$out/e1280.safetensors --heldout
$PY -u native_reader_capacity_ladder.py $out/ladder-heldout-stable.json \
  211:full36:$out/e1200.safetensors 211:full36:$out/e1240.safetensors --heldout
crossed=$($PY -c "import json,sys; (r,)=json.load(open(sys.argv[1]))['results'].values(); print(int(r['k8_report']['ce'] <= 3.0))" \
  $out/ladder-heldout.json)
echo "s211 full36/ref e1280 crossed=$crossed"
if [ "$crossed" = 1 ]; then
  $PY -u native_reader_capacity_dynamic.py fixed36 --start 1280 --entities 40000 --fmt multicopy-mixrep --mother-tag=$tag \
    --seed 211 --recipe36 ref --steps 12000 --lr 3e-5 --cuda-graphs > $LOG/mixrep-ft-fixed36-s211-ref$tag-lr3e-5.log 2>&1
fi
