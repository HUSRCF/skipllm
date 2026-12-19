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

## 4. DiamondHill 調優接手

接手時先核對卡位，再選工作負載。HIP 0／1、2／3、4／5、6／7 各成一個實體 MI250 封裝，HIP 與 AMD SMI 序號用 PCI BDF 對照。4B SFT 配對使用 HIP 4–7 時，可讓 HIP 0 和 2 各跑一個單 GCD 重播，並讓 HIP 1、3 空著。正式多卡吞吐與擴展測試應獨占所用封裝，並記錄 rank 至 GCD 的對應。[拓撲和計時口徑](qwen35-4b-self-distill.md#dp4-訓練期間使用空閒-gcd)

| 工作負載 | 目前可用的對照與接手入口 |
| --- | --- |
| 原生 FineWeb `21↔36` | 單 GCD **46,794 tokens/s**，同工作量 RTX 4090 為 **49,534 tokens/s**，相對吞吐 **94.47%**。每次更新 524,288 tokens，MI250 用 48 列主微批和 32 列尾批。`vocab-deferred-weight-matched` 可重跑同 GCD 的 32 步反序配對。比較時鎖定 token 數、資料、種子及路由分組。[對照紀錄](diamondhill-training-throughput.md#深淺路徑的詞表投影合併) |
| Qwen3.5-0.8B + FLA 蒸餾 | 線上教師與離線 Top-64 快取要分開報告。數學 CoT 一併記錄輸入位置/s 和有效監督 token/s。從先導文件找模型、環境、快取格式及重跑入口。[蒸餾入口與快取](qwen35-reader-pilot.md#離線-cot-蒸餾) |
| Qwen3.5-4B Registered-v2 SFT | DiamondHill 模型在 `/media/PM4500/skipllm/models/Qwen3.5-4B`。使用文字權重、BF16、ZeRO-1 及分路 Tail 作參照。`qwen-tail-packed-long` 是 64 步配對，完整合併 Tail 為 **4,200 輸入位置/s**，分路 **4,161**。數學交錯 CE 高 **0.00504 nats**，FineWeb CE 高 **0.00006 nats**，保留兩臂讀數。[64 步稽核](../results/diamondhill-perf/rocm/qwen35-4b-self-distill/sft-profile/tripled-tail/dp4-long/summary.json) |
| 4B 權重梯度排程 | `qwen-deferred-sft-projections-copy-down` 單 GCD 重播，數學快 **1.06%–1.20%**，FineWeb 快 **2.99%–3.10%**。四卡用 `qwen-deferred-math-dp4` 驗證數學 `no_sync` 累積，最後一個 FineWeb 微批沿用原反向並觸發 DDP 歸約。第 1、4 步的歸約梯度、更新後參數與 AdamW 分片均逐位元一致。[單 GCD 與四卡稽核](../results/diamondhill-perf/rocm/qwen35-4b-self-distill/sft-profile/deferred-projections/) |
| Qwen3.5-9B 自蒸餾 | HIP 0–3。正式 SFT 用 `--pipelined-adamw-gib 9` 啟用雙緩衝，可加 `--zero-allgather` 啟用分片梯度裁切與權重同步。4,096 上下文可加 `--fused-9b-sft` 與成對詞表反向旗標，正式入口短測達 2,460 輸入位置／秒。[四卡配置與接續](qwen35-9b-dp4.md#正式-sft-與接續) · [4,096 算子旗標](qwen35-9b-dp4.md#4096-算子組合) |

### 9B 4,096 上下文接手配方

在 DiamondHill 的 SkipLLM 程式目錄執行，使用 `gemma4-cpu` 的 ROCm PyTorch、FLA 0.6.0 和本機 9B BF16 權重。下列配方每個全域更新含 64 個數學樣本及 8 列長度 4,096 的 FineWeb 重播，每卡每微批各取一列。資料清單使用 `context=4096`、`row_width=4097`，最後一個 token 用於右移標籤。先確認 HIP 0–3 的計算程序與顯存占用，再由訓練入口取得共享鎖。[正式入口](../qwen_native_skip_sft.py) · [4,096 資料口徑](qwen35-9b-dp4.md#4096-上下文壓測)

```bash
root=/media/PM4500/skipllm
base="$root/results/qwen35-9b-native-probe-20261206"
data=/media/P4501/skipllm-runs/qwen35-9b-context4096-20261207ak/data/4096
out=$(mktemp -d /media/P4501/skipllm-runs/qwen35-9b-handoff.XXXXXX)
py=/home/pc/anaconda3/envs/gemma4-cpu/bin/python
export PYTHONPATH="$PWD:$base/code:$root/qwen35-reader-pilot/deps/fla-0.6.0:$root"

"$py" qwen_native_skip_sft.py launch --rocm --devices 0 1 2 3 --mode dyn20_32 \
  --model "$root/models/Qwen3.5-9B" --data "$data" --out "$out" \
  --context 4096 --epochs 1 --max-steps 8 --benchmark-warmup 2 --benchmark-eval \
  --batch-math 1 --math-micro-per-step 16 --batch-fineweb 1 --replay-micro-per-step 2 \
  --bf16-zero --zero-allgather --pipelined-adamw-gib 9 --retain-grad-buckets \
  --layer-checkpoint-threshold 1024 --fla-conv-backward --chunk 128 \
  --retain-math-vocab-projection --retain-replay-vocab-rows 4096 \
  --precompute-token-indices --precompute-batch-counts --reuse-oracle-kl \
  --fused-replay-vocab-gradient --paired-replay-vocab-gradient \
  --paired-replay-vocab-input-gradient --fused-9b-sft \
  --router-mask-warmup 1 --inter-kl-weight 0.2 --warmup-steps 2 \
  --lr 1.5e-5 --lr-min 1.5e-6 --seed 3417 --eval-batch 1 --eval-every 100 --log-every 1 \
  --gemm-table "$base/dp4-sft-gemm-20261206i/scan/tuned.csv"
```

以 `design.json` 核對深度、資料與旗標，用 `benchmark.json` 同時讀輸入位置和有效監督 token 的吞吐。正式入口的八步配對在後六步達 **2,460 輸入位置／秒**，峰值保留 **60.07 GiB／GCD**。獨立長題壓測包含 64 個滿 4,096 位置的樣本，峰值 **60.73 GiB／GCD**。新卷積核心留在探針，整步只多 **0.40%**，落在跨輪波動內。[正式入口配對](../results/diamondhill-perf/rocm/qwen35-9b-dp4/runs/bm/summary.json) · [卷積配對](../results/diamondhill-perf/rocm/qwen35-9b-dp4/runs/bo/conv-training-summary.json)

DiamondHill 新開的 9B 全參長訓建議用 `--resume-every 400`，改成正式訓練步數並移除兩個跑分旗標。評估與權重封存頻率另設。舊作業沿用原本的間隔、設定和輸出目錄重啟，入口從 `resume/latest.json` 載入最近通過讀回校驗的世代。若近期頻繁中斷，可在新作業改用 200 步。[存檔成本與回退風險](qwen35-9b-dp4.md#全參長訓的復原間隔)

9B 的完整復原點約 **125.47 GB**，P4501 至少要容納新舊兩代與輸出權重。重疊寫入和 SHA-256 的配對為 **323.4 → 315.7 秒**，五個檔案雜湊一致。從第 3 步接續到第 5 步，完整模型和四份 AdamW 狀態與不中斷的對照逐位元一致。[存檔與接續細節](qwen35-9b-dp4.md#復原點直接寫入與平行校驗)

上面指令測的是 9B DP4 SFT。單 GCD 與 4090 的相對吞吐請用表中的同工作量 FineWeb 配對。恢復任何遠端輪次前，以原本的輸出目錄查程序和終態，再決定是否重啟。保留日誌、程式、資料清單和小型摘要供複驗。

### 4B 跑分紀錄回收

以上一次 4B 長配對為例，可用現有標籤重讀結果。`--collect` 匯出日誌與數值報表，接著用 `sft-stress-audit.py` 比對輸入／監督量、首步梯度與優化器雜湊，以及留出結果。`exit=0` 表示程式跑完，數值是否逐位元一致要看 `summary.json` 的 `audit` 欄位。

```bash
SKIPLLM_SCREEN=results/diamondhill-perf/rocm/parity-packed-gqa-forward/deploy-screen.py
SKIPLLM_AUDIT=results/diamondhill-perf/rocm/qwen35-4b-self-distill/sft-stress-audit.py
SKIPLLM_TAIL_RUN=screen-qwen-sft-tail-packed-long-20261204t0608z
SKIPLLM_REVIEW=$(mktemp -d /tmp/skipllm-handoff.XXXXXX)

python3 "$SKIPLLM_SCREEN" --status "$SKIPLLM_TAIL_RUN"
python3 "$SKIPLLM_SCREEN" --collect "$SKIPLLM_REVIEW/tail.tar.gz" "$SKIPLLM_TAIL_RUN"
python3 "$SKIPLLM_AUDIT" "$SKIPLLM_REVIEW/tail.tar.gz" "$SKIPLLM_TAIL_RUN" \
  --protocol tail-packed-long --out "$SKIPLLM_REVIEW/audit"
```

歸檔保留原始小型日誌、配方與稽核報表。模型權重、`resume.pt`、教師快取及每檔大於 5 MB 的資料留在原機。

## 其他實驗入口

| 工作 | 從這裡開始 |
| --- | --- |
| 合成閉卷容量 | [混合預訓練](../native_reader_capacity_mixreport.py)、[報告微調](../native_reader_capacity_dynamic.py)、[逐層探針](../native_reader_capacity_route_scan.py)、[線上選擇器](../native_reader_capacity_selector.py) · [複驗流程](native-reader-12p8-report-replication.md) |
| Qwen3.5-0.8B 蒸餾 | [熱啟動訓練](../native_reader_qwen35_pilot.py)、[離線教師快取](../native_reader_qwen35_cached.py) · [先導流程與環境](qwen35-reader-pilot.md) |
| Qwen3.5-0.8B／4B 數學 CoT 原生跳層 | [模型與快取解碼](../qwen_native_skip.py)、[對稱交錯 SFT](../qwen_native_skip_sft.py)、[評測與計時](../qwen_native_skip_eval.py)、[終測與伴隨診斷](../qwen_v3_final_eval.py) · [雙尺度終測與機理報告](qwen35-native-skip-math-cot.md) |
| Qwen3.5-4B 原生自蒸餾 | [三路吞吐、ZeRO-1 與 4090 計時](qwen35-4b-self-distill.md) |
