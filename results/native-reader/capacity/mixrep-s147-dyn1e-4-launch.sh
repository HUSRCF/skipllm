#!/usr/bin/env bash
# LR sensitivity of the s147 dynamic arm: ce-gain selector on the 1e-4 dynamic fine-tune, locked on dev
# held-out with the same rule (template_rate or best cut with short >= 0.78), then the same final test
# comparison as mixrep-final-heldout.json (identical static candidates). GPU 6, not timing-sensitive.
set -euo pipefail
cd /data/zhuoxu/hipfire/skipllm
PY=/data/zhuoxu/miniconda3/envs/aris-vllm/bin/python
CAP=results/native-reader/capacity
LOG=$CAP/logs
S=$CAP/d192-n40000-s147
R=$S/report-dynamic-fmt-multicopy-mixrep
T=-restart-e1140-lr0.0003-stable100
run=$R/dynamic-from-e1180-lr0.0001-s12000-graph
$PY -u native_reader_capacity_selector.py $run --entities 40000 --fmt multicopy-mixrep --seed 147 --recipe36 ref \
  --target ce-gain --short-fractions .75 .78 .79 .8 .81 .825 .84 > $LOG/mixrep-selector-ce-gain-s147-$(basename $run).log 2>&1
$PY -u native_reader_capacity_mixrep_final.py --seed 147 --recipe36 ref \
  --fixed26 $S/ffn1-split-fmt-multicopy-mixrep/static26/e1180.safetensors $R/fixed26-from-e1180-lr3e-05-s12000-graph \
            $R/fixed26-from-e1180-lr0.0003-s12000-graph $S/ffn1-split-fmt-multicopy-mixrep$T/static26/e1280.safetensors \
            $S/report-dynamic-fmt-multicopy-mixrep$T/fixed26-from-e1280-lr3e-05-s12000-graph \
  --fixed36 $S/ffn1-ref-fmt-multicopy-mixrep/full36/e1180.safetensors $R/fixed36-from-e1180-lr3e-05-s12000-graph \
            $R/fixed36-from-e1180-lr0.0003-s12000-graph \
  --dynamic $run --out $S/report-diagnostics/mixrep-final-heldout-dyn1e-4.json > $LOG/mixrep-final-s147-dyn1e-4.log 2>&1
