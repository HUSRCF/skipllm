set -euo pipefail
cd /media/PM4500/skipllm/diamondhill-perf
gpu="$1"
shift
export ROCR_VISIBLE_DEVICES="$gpu" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 TORCHINDUCTOR_COMPILE_THREADS=1
export PYTHONPATH="$PWD/code/attention-pairs:$PWD/code/attention-search-next:$PWD/code/tail-micro-validation:$PWD/code:$PWD/deps-ck"
py=/home/pc/anaconda3/envs/gemma4-cpu/bin/python
case "$gpu" in
  2) p0=0; p1=1 ;;
  4) p0=6; p1=7 ;;
  *) exit 2 ;;
esac
for trial in "$@"; do
  amd-smi process -g "$p0" "$p1" --json | python3 -c 'import json,sys;x=json.load(sys.stdin);assert len(x)==2 and not any(isinstance(p,dict) and isinstance(p.get("process_info"),dict) for v in x for p in v["process_list"])'
  out="runs/parity-attention-two-seeds/$trial"
  mkdir -p "$out"
  seed="${trial%%-*}"
  impl=(code/tail-micro-validation/streamed_vocab_probe.py)
  if [[ "$trial" == *-pipeline-ck ]]; then
    impl=(code/attention-pairs/packed_gqa_backward_probe.py --train-pipeline-ck)
  fi
  timeout --signal=TERM --kill-after=12s 630s "$py" -m torch.distributed.run --standalone --nproc-per-node=1 "${impl[@]}"     --stream-vocab-joint --probe-audit "$out/audit.json" --probe-audit-step 1 --probe-cpu-init     --data validation-data-16m --out "$out" --benchmark --benchmark-eval --eval-every 8     --layers 36 --dynamic --deep-only-steps 0 --router-group-rows 8 --compile-projections --compile-head --wave64-swiglu     --micro 48 --batch-rows 512 --head-chunk 16384 --steps 32 --bench-warmup 8 --warm-steps 8 --stable-steps 28 --log-every 4     --memory-gib 56 --seed "$seed" --tuning-table runs/parity-large-micro-router-grain/b48-tuning-complete/tuning.csv     --aotriton-sequence-output --aotriton-split-library runs/parity-attention-layout-gcd6/liblayout.so > "$out/step.log" 2>&1
  cat "$out/done.json"
  tail -1 "$out/dev.jsonl"
done
