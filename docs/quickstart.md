# SkipLLM 快速入門

原生共享 KV 模型把前段稱為 Writer、後段稱為 Reader。以 `21↔36` 為例，前 18 層 Writer 始終執行，並投影出一份共享 KV 供 Reader 讀取。短路徑執行第 1–18、34–36 層，深路徑執行全部 36 層。Reader 只讀取共享 KV，因此在輸入 token 序列相同的情況下，切換路徑不會改變後續 token 可讀取的快取。下文以一為起點描述層數，Python 的 `skip` 索引從零起算。[模型實作](../native_reader_model.py)

## 1. 本機 CPU 驗證

從專案根目錄執行。本機驗證使用 `aris-vllm` 環境的 PyTorch 2.11.0。這個範例用隨機初始化的小模型，比對「短路徑預填、深路徑解碼」與完整前綴重算的最末位置 logits。

```bash
SKIPLLM_PYTHON=/data/zhuoxu/miniconda3/envs/aris-vllm/bin/python
"$SKIPLLM_PYTHON" - <<'PY'
import torch
from native_reader_model import ReaderLM, Shape

torch.set_num_threads(1)
torch.manual_seed(0)
shape = Shape(width=64, heads=4, kv_heads=2, vocab=128, max_seq=32,
              layers=6, split=3, keep_tail=1, ffn_hidden=128)
model = ReaderLM(shape, shared=True).eval()
model.init_weights()
prompt = torch.tensor([[12, 25, 37, 7]])
step = torch.tensor([[42]])
with torch.inference_mode():
    cache = model.allocate(batch=1, capacity=8)
    model(prompt, skip=shape.short_skip(), cache=cache, last=True)
    cached = model(step, cache=cache, pos=prompt.size(1), last=True)
    recomputed = model(torch.cat((prompt, step), dim=1), last=True)
    torch.testing.assert_close(cached, recomputed, atol=1e-5, rtol=1e-4)
print('OK', tuple(cached.shape), 'skip =', list(shape.short_skip()))
PY
```

預期輸出為 `OK (1, 1, 128) skip = [3, 4]`。

## 2. 本機 RTX 4090 試跑 FineWeb

沿用上面的 Python，用 `nvidia-smi` 找一張空閒卡並替換 `SKIPLLM_GPU`。本機資料已預先打包，每列有 1,025 個 token，右移一位取得 1,024 個訓練標籤。兩步測試從第一步就啟用雙路徑，寫入暫存目錄。[訓練入口](../native_reader_web_train.py) · [資料打包](../native_reader_web_pack.py)

```bash
SKIPLLM_GPU=6
SKIPLLM_DATA=/data/zhuoxu/datasets/skipllm-native-250m-t1024
SKIPLLM_OUT=$(mktemp -d /tmp/skipllm-quickstart.XXXXXX)

CUDA_VISIBLE_DEVICES="$SKIPLLM_GPU" "$SKIPLLM_PYTHON" -m torch.distributed.run \
  --standalone --nproc-per-node=1 -m native_reader_web_train \
  --data "$SKIPLLM_DATA" --out "$SKIPLLM_OUT" \
  --layers 36 --dynamic --deep-only-steps 0 \
  --steps 2 --warm-steps 1 --stable-steps 1 --micro 1 --batch-rows 2 \
  --benchmark --bench-warmup 1 --log-every 1 --memory-gib 12

cat "$SKIPLLM_OUT/done.json"
```

成功時 `done.json` 會記錄 `step: 2` 和 `tokens: 4096`，`curve.jsonl` 會記錄兩步的深、短路徑 loss 與路由 loss。`--benchmark` 只寫跑分記錄。要試固定 26 層，使用 `--layers 26` 並移除 `--dynamic`。

正式訓練以 `--micro` 指定每卡微批列數，`--batch-rows` 指定全域每步列數。使用相同設定和輸出目錄重啟時，訓練器會從 `resume.pt` 續跑。使用 `--pause-file` 的正式作業可在更新邊界存檔退出，續跑前先移除暫停檔案。評測由開發集選定單一門檻，再用保留集比較 BPB，並在同一張乾淨卡上交錯測量 batch 1 延遲。[成對訓練](../native_reader_web_pair.py) · [評測入口](../native_reader_web_eval.py)

## 3. DiamondHill 跑分與回收

本機啟動腳本會把程式打包成一次 SSH 傳輸，遠端驗證 SHA-256 後以 `setsid` 在背景執行。以下單 GCD 範例固定用 HIP 0，啟動前先確認該卡與同封裝的另一個 GCD 都空閒。計畫依賴 DiamondHill 上既有的 ROCm 環境和跑分資料。[打包腳本](../results/diamondhill-perf/rocm/parity-packed-gqa-forward/deploy-screen.py) · [吞吐與數值核對記錄](diamondhill-training-throughput.md)

```bash
SKIPLLM_SCREEN=results/diamondhill-perf/rocm/parity-packed-gqa-forward/deploy-screen.py
SKIPLLM_RUN="screen-quickstart-$(date -u +%Y%m%dt%H%M%Sz)"
"$SKIPLLM_PYTHON" "$SKIPLLM_SCREEN" --help
"$SKIPLLM_PYTHON" "$SKIPLLM_SCREEN" "$SKIPLLM_RUN" --plan delta-schedule
"$SKIPLLM_PYTHON" "$SKIPLLM_SCREEN" "$SKIPLLM_RUN" --status
```

若連線中斷，用原本的名稱查 `--status`。`exit` 出現整數後，即可用同一名稱回收結果。`0` 表示作業成功，其他整數可從回收包內的日誌追查。回收包收錄每份至多 5,000,000 bytes 的日誌、報表等小檔案。

```bash
"$SKIPLLM_PYTHON" "$SKIPLLM_SCREEN" "$SKIPLLM_RUN" \
  --collect "results/diamondhill-perf/${SKIPLLM_RUN}.tar.gz"
```

回收後看 `hip0.json` 的 `pairs`。原版與候選在同一 GCD 依 `原版 → 候選 → 候選 → 原版` 次序測量，先核對兩組 `exact`，再讀整步 `tps` 與 `speedup_pct`。`delta-schedule` 是可重跑的對照案例，先前整步吞吐低了 0.42%–0.56%。[正反序核對程式](../results/diamondhill-perf/rocm/parity-packed-gqa-forward/abba.py)

## 其他實驗入口

| 工作 | 從這裡開始 |
| --- | --- |
| 合成閉卷容量 | [混合預訓練](../native_reader_capacity_mixreport.py)、[報告微調](../native_reader_capacity_dynamic.py)、[逐層探針](../native_reader_capacity_route_scan.py)、[線上選擇器](../native_reader_capacity_selector.py) · [複驗流程](native-reader-12p8-report-replication.md) |
| Qwen3.5-0.8B 蒸餾 | [熱啟動訓練](../native_reader_qwen35_pilot.py)、[離線教師快取](../native_reader_qwen35_cached.py) · [先導流程與環境](qwen35-reader-pilot.md) |
| Qwen3.5-0.8B 數學 CoT 原生跳層 | [模型與快取解碼](../qwen_native_skip.py)、[對稱交錯 SFT](../qwen_native_skip_sft.py)、[評測與計時](../qwen_native_skip_eval.py) · [實驗與切點消融](qwen35-native-skip-math-cot.md) |
| Qwen3.5-4B 原生自蒸餾 | [三路吞吐、ZeRO-1 與 4090 計時](qwen35-4b-self-distill.md) |
