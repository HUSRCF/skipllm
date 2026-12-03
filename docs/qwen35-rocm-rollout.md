# X570 與 Precision 的 Qwen3.5-9B Rollout

兩台使用獨立的 `conda-vllm-qwen35` 環境，原生安裝 vLLM `0.23.0+rocm723`。模型採 BF16，單張卡 `TP=1`。Precision 可以將兩張 W7900 分配給不同的分片。

| 主機 | 執行目錄 | 模型目錄 |
| --- | --- | --- |
| X570 | `/media/990Pro/skipllmDATA/vllm-test` | `/home/husrcf/Code/skipllm/Qwen3.5-9B` |
| Precision | `/media/990Pro/skipllm-vllm` | `/media/990Pro/skipllm-vllm/models/Qwen3.5-9B` |

在目標主機設定 `run_root` 和 `model`，再為各作業指定空閒卡及唯一的分片號。以下抽取 400 題 pilot 中的一個四題分片，每題生成四條。

```bash
cd "$run_root/rollout-code"
if [ -d "$run_root/mpi-runtime/usr/lib/x86_64-linux-gnu" ]; then
  export LD_LIBRARY_PATH="$run_root/mpi-runtime/usr/lib/x86_64-linux-gnu${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
fi
export PYTHONPATH="$run_root/rocm-rollout-startup${PYTHONPATH:+:$PYTHONPATH}"
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false \
VLLM_ROCM_USE_AITER=0 VLLM_NO_USAGE_STATS=1 DO_NOT_TRACK=1 OMP_NUM_THREADS=2 \
SKIPLLM_ROCM_GDN_KKT_TILE=1 \
"$run_root/conda-vllm-qwen35/bin/python" qwen_math_cot_rollout.py \
  --data "$run_root/registered-v2" --partition pilot \
  --model "$model" --out "$run_root/smoke-9b" \
  --rocm --tp 1 --devices 0 --modes sample4 \
  --num-shards 100 --shard-index 0 --max-tokens 384 \
  --teacher-style compact --max-model-len 1024 \
  --max-num-seqs 8 --max-num-batched-tokens 1024 \
  --gpu-memory-utilization .82 --enforce-eager
```

`--rocm` 在載入 PyTorch 之前用 `amd-smi` 檢查程序、鎖定所選的物理卡，再設定 ROCm 可見裝置。每個分片產出 `raw.jsonl` 和 `shard-meta.json`。正式分片使用讓任務指定的同一個 `--num-shards` 值與互斥的 `--shard-index`。將所有分片收回同一輸出樹後，可沿用 `qwen_math_cot_rollout.py --merge-only` 的驗收。遠端資料目錄包含 `registered-v2` 的 `train` 和 `pilot`。

X570 的首次預檢在 GDN 的 `chunk_scaled_dot_kkt` 上進入昂貴的 27 組 Triton 調優。上述啟動路徑把該算子的調優集合限制為原本就支援的 `BK=32`、4 warps、2 stages，保留同一算子與 BF16 計算。只在 vLLM 的子程序套用。Precision 的 MPI 共享函式庫放在任務目錄下，由啟動命令載入。

## 驗收結果

兩台的四片 9B 權重都與本機 SHA-256 一致。生成使用 `enable_thinking=False`、緊湊提示、`n=4`、384-token 上限。

| 主機與裝置 | 題數 | 通過末答核驗 | 生成 tokens/s |
| --- | ---: | ---: | ---: |
| X570 R9700，GPU 0 | 4 | 15/16 | 78.8 |
| Precision W7900，GPU 0 | 4 | 16/16 | 122.2 |
| X570 R9700，GPU 0 | 16 | 59/64 | 310.8 |
| Precision W7900 Dual Slot，GPU 1 | 16 | 58/64 | 431.9 |

16 題短測使用 `--num-shards 25 --shard-index 0 --max-num-seqs 32 --max-num-batched-tokens 2048`。生成吞吐由各分片的實測生成時間與 token 數計算。Precision 兩張卡的短測同時進行，各自使用 `TP=1`。
