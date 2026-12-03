#!/usr/bin/env bash
# Is the seed-211 scratch static26 under-trained at e1040? Its annealed recall (10.05 Mbit) trails the multicopy
# mother (11.02 Mbit) by ~1 Mbit at every stable milestone from e300 to e1000. Restart from the scratch e1000
# weights (fresh AdamW, 96-update warmup, LR 1e-3 as in the scratch run), stable to e1200, cosine to 10% by e1240.
# Then the pool/held-out recall split and both ladders at e1240. GPU 6.
set -euo pipefail
cd /data/zhuoxu/hipfire/skipllm
PY=/data/zhuoxu/miniconda3/envs/aris-vllm/bin/python
CAP=results/native-reader/capacity
S=$CAP/d192-n40000-s211
out=$S/ffn1-split-fmt-mixrep-restart-e1000-lr0.001-stable200/static26
$PY -u native_reader_capacity_mixreport.py static26 split --seed 211 --from-scratch-run --start 1000 --stable 200 --lr 1e-3
$PY -u native_reader_capacity_pool_gap.py $S/report-diagnostics/pool-gap-s211-static26-extend.json \
  211:static26:$out/e1200.safetensors 211:static26:$out/e1240.safetensors
$PY -u native_reader_capacity_ladder.py $out/ladder.json 211:static26:$out/e1240.safetensors
$PY -u native_reader_capacity_ladder.py $out/ladder-heldout.json 211:static26:$out/e1240.safetensors --heldout
