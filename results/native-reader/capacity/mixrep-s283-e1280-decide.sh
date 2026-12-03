#!/usr/bin/env bash
# GPU 3. Replaces the unconditional s283 waiter in mixrep-extend-ft-fix-launch.sh (stopped 04:40).
# 1. s147 wide-surrogate replays (4096, 5120) of the final e1280-opponent timing trace, while the GPU is idle.
# 2. Wait for the s283 full36/split extension ladders at e1280 and branch on teacher-forced k8_report CE:
#    crossed  (held-out CE <= 3.0): fixed36 + dynamic 3e-5 fine-tunes, ce-gain selector, final test comparison
#             against the rescued s283 fixed26 candidates.
#    flat     (pool and held-out CE >= 6.8): short diagnostic (b) from e1280, fixed36 at 3e-4, 12,000 steps:
#             BLANK count ramped 1..6 over 6,000 steps (8 prompt fields), and the standard curriculum as the
#             matched control. Both scored with standard 6-BLANK reports.
#    otherwise: write the decision file and stop for discussion.
set -euo pipefail
cd /data/zhuoxu/hipfire/skipllm
PY=/data/zhuoxu/miniconda3/envs/aris-vllm/bin/python
CAP=results/native-reader/capacity
LOG=$CAP/logs
S147=$CAP/d192-n40000-s147
TRACE=$S147/report-diagnostics/mixrep-timing-b1-4090-final.json
for w in 4096 5120; do
  $PY -u native_reader_capacity_timing.py wide --width $w --trace $TRACE --repeats 2 \
    --out $S147/report-diagnostics/mixrep-wide-w$w-4090.json > $LOG/mixrep-wide-s147-w$w.log 2>&1
done

S=$CAP/d192-n40000-s283
tag=-restart-e1140-lr0.0003-stable100
mother=$S/ffn1-split-fmt-multicopy-mixrep$tag/full36
until [ -f $mother/ladder-heldout.json ]; do sleep 60; done
sleep 30
decision=$($PY - "$mother" <<'EOF'
import json, sys
from pathlib import Path
d = Path(sys.argv[1])
ce = {}
for name in ("ladder.json", "ladder-heldout.json"):
    (row,) = json.loads((d/name).read_text())["results"].values()
    ce[name] = row["k8_report"]["ce"]
if ce["ladder-heldout.json"] <= 3.0:
    print("crossed")
elif min(ce.values()) >= 6.8:
    print("flat")
else:
    print("rising")
(d/"decision.json").write_text(json.dumps(dict(k8_report_ce=ce), indent=1))
EOF
)
echo "s283 full36 e1280 decision: $decision" | tee -a $mother/decision.log
ft() {  # arm lr extra...
  local arm=$1 lr=$2; shift 2
  echo "$PY -u native_reader_capacity_dynamic.py $arm --start 1280 --entities 40000 --fmt multicopy-mixrep --mother-tag=$tag --seed 283 --recipe36 split --steps 12000 --lr $lr --cuda-graphs $* > $LOG/mixrep-ft-$arm-s283-split$tag-lr$lr${1:+-$(echo $* | tr -d ' -')}.log 2>&1"
}
R=$S/report-dynamic-fmt-multicopy-mixrep
RT=$S/report-dynamic-fmt-multicopy-mixrep$tag
case $decision in
  crossed)
    eval "$(ft fixed36 3e-5)"
    eval "$(ft dynamic 3e-5)"
    run=$RT/dynamic-from-e1280-lr3e-05-s12000-srcsplit-graph
    $PY -u native_reader_capacity_selector.py $run --entities 40000 --fmt multicopy-mixrep --seed 283 \
      --recipe36 split --target ce-gain --short-fractions .75 .78 .79 .8 .81 .825 .84 \
      > $LOG/mixrep-selector-ce-gain-s283$tag.log 2>&1
    $PY -u native_reader_capacity_mixrep_final.py --seed 283 --recipe36 split \
      --fixed26 $S/ffn1-split-fmt-multicopy-mixrep/static26/e1180.safetensors $R/fixed26-from-e1180-lr0.0003-s12000-graph \
                $S/ffn1-split-fmt-multicopy-mixrep$tag/static26/e1280.safetensors $RT/fixed26-from-e1280-lr3e-05-s12000-graph \
      --fixed36 $mother/e1280.safetensors $RT/fixed36-from-e1280-lr3e-05-s12000-srcsplit-graph \
      --dynamic $run --out $S/report-diagnostics/mixrep-final-heldout.json > $LOG/mixrep-final-s283.log 2>&1
    ;;
  flat)
    eval "$(ft fixed36 3e-4 --blank-ramp 6000)" &
    eval "$(ft fixed36 3e-4)" &
    wait
    ;;
esac
