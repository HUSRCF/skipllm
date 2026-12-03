#!/usr/bin/env bash
# GPU 3, sequential so that no training shares the GPU during timing.
# 1. Batch-1 timing with exactly the dev-picked static opponents of each final comparison (read from
#    mixrep-final-heldout.json), for s147 and s211 (post-hoc mixrep line), plus wide replays of the new traces.
# 2. s211 full36/ref extension: the run itself is a Codex job (pid 411821, same output dir; the duplicate Kiro
#    chain was stopped at 07:33). After its e1280 ladders: held-out ladders at e1200/e1240 into a separate file,
#    and, only if held-out k8_report CE <= 3.0, a fixed36 3e-5 fine-tune.
# 3. Same timing for the scratch seeds 331 and 379 once their final comparisons exist, then 211 scratch.
set -euo pipefail
cd /data/zhuoxu/hipfire/skipllm
PY=/data/zhuoxu/miniconda3/envs/aris-vllm/bin/python
CAP=results/native-reader/capacity
LOG=$CAP/logs
timing() {  # seed final.json out-tag
  local seed=$1 final=$2 tag=$3 S=$CAP/d192-n40000-s$1
  read -r f26 f36 dyn < <($PY -c "import json,sys; j=json.load(open(sys.argv[1])); print(j['static']['fixed26']['pick'], j['static']['fixed36']['pick'], j['dynamic']['run'])" $final)
  $PY -u native_reader_capacity_timing.py narrow --fixed26 $f26 --fixed36 $f36 --dynamic $dyn --selector-target ce-gain \
    --entities 40000 --seed $seed --cases 32 --min-short .78 --repeats 2 --out $S/report-diagnostics/$tag-timing-b1-4090.json \
    > $LOG/$tag-timing-s$seed.log 2>&1
  for w in 4096 5120; do
    $PY -u native_reader_capacity_timing.py wide --width $w --trace $S/report-diagnostics/$tag-timing-b1-4090.json --repeats 2 \
      --out $S/report-diagnostics/$tag-wide-w$w-4090.json > $LOG/$tag-wide-s$seed-w$w.log 2>&1
  done
}
timing 147 $CAP/d192-n40000-s147/report-diagnostics/mixrep-final-heldout.json mixrep-picked
timing 211 $CAP/d192-n40000-s211/report-diagnostics/mixrep-final-heldout.json mixrep-picked

tag=-restart-e1140-lr0.0003-stable100
ref=$CAP/d192-n40000-s211/ffn1-ref-fmt-multicopy-mixrep$tag/full36
until [ -f $ref/ladder-heldout.json ]; do sleep 60; done; sleep 30
$PY -u native_reader_capacity_ladder.py $CAP/d192-n40000-s211/report-diagnostics/ladder-ref-extend-stable-heldout.json \
  211:full36:$ref/e1200.safetensors 211:full36:$ref/e1240.safetensors --heldout
crossed=$($PY -c "import json,sys; (r,)=json.load(open(sys.argv[1]))['results'].values(); print(int(r['k8_report']['ce'] <= 3.0))" $ref/ladder-heldout.json)
echo "s211 full36/ref e1280 crossed=$crossed"
if [ "$crossed" = 1 ]; then
  $PY -u native_reader_capacity_dynamic.py fixed36 --start 1280 --entities 40000 --fmt multicopy-mixrep --mother-tag=$tag \
    --seed 211 --recipe36 ref --steps 12000 --lr 3e-5 --cuda-graphs > $LOG/mixrep-ft-fixed36-s211-ref$tag-lr3e-5.log 2>&1
fi

for seed in 331 379 211; do
  final=$CAP/d192-n40000-s$seed/report-diagnostics/mixrep-scratch-final-heldout.json
  until [ -f $final ]; do sleep 120; done
  timing $seed $final mixrep-scratch
done
