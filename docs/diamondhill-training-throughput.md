# DiamondHill 單 GCD 訓練吞吐

以同一模型、種子、上下文長度和每次更新的 token 數與單張 RTX 4090 配對。計時包含前向、loss、反向、梯度裁切和 fused AdamW。算子基準使用裝置上的固定輸入，編譯和暖機時間另計。另在同一批 FineWeb-Edu 訓練資料上用正式訓練入口複測。[單裝置基準](../native_reader_training_bench.py) · [4090 配對排程](../results/diamondhill-perf/compare-4090-launch.json)

DiamondHill 使用 gfx90a 單 GCD、PyTorch `2.12.0a0+git78258b9`、HIP `7.14.60850` 和 BF16 autocast。GCD 編號採 HIP 順序，HIP 4 和 6 分別對應 `amd-smi` 的 6 和 4。單裝置剖析使用這兩顆 GCD，多裝置改用 HIP 4–7。4090 使用 PyTorch `2.11.0+cu130`，量測程式等待空卡並檢查其他程序。

## 4090 配對基準

每個比值以單 GCD 的吞吐除以單張 4090 的吞吐。固定輸入基準使用相同模型配置、**相同每次更新 token 數**和已暖機的訓練步。FineWeb 使用同一個 1,024 列打包資料切片及相同訓練入口，兩邊的資料指紋一致。微批大小若因顯存而不同，表上另列。[配對及 DP 資料摘要](../results/diamondhill-perf/paired-throughput.json)

| 負載 | 每步 tokens | MI250 微批 × 累積 | 4090 微批 × 累積 | MI250 tokens/s | 4090 tokens/s | 比值 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| TorchTitan 26 層，實數 RoPE | 16,384 | 16 × 1 | 16 × 1 | 49.40k | 70.19k | 70.4% |
| TorchTitan 26 層，實數 RoPE | 32,768 | 32 × 1 | 16 × 2 | 53.61k | 70.87k | 75.6% |
| TorchTitan 26 層，MI250 合併 Gate/Up 與 Wave64 SwiGLU | 32,768 | 32 × 1 | 16 × 2 | 55.52k | 70.87k | 78.3% |
| Native Reader 固定 26 層，固定輸入 | 16,384 | 16 × 1 | 8 × 2 | 50.14k | 64.88k | 77.3% |
| FineWeb 固定 26 層 | 32,768 | 32 × 1 | 16 × 2 | 53.78k | 65.02k | 82.7% |
| FineWeb 動態 36 層，兩條路徑 | 16,384 | 8 × 2 | 8 × 2 | 30.38k | 42.24k | 71.9% |
| FineWeb 固定 26 層，擴大編譯範圍 | 32,768 | 32 × 1 | 8 × 4 | 59.24k | 76.42k | 77.5% |
| FineWeb 動態 36 層，擴大編譯範圍 | 32,768 | 32 × 1 | 8 × 4 | 37.28k | 48.42k | 77.0% |
| FineWeb 固定 26 層，MI250 分離式注意力反向 | 32,768 | 32 × 1 | 8 × 4 | 60.96k | 76.42k | 79.8% |
| FineWeb 動態 36 層，MI250 分離式注意力反向 | 32,768 | 32 × 1 | 8 × 4 | 38.18k | 48.42k | 78.8% |
| FineWeb 固定 26 層，MI250 分離式反向與 Wave64 SwiGLU | 32,768 | 32 × 1 | 8 × 4 | 62.50k | 76.42k | 81.8% |
| FineWeb 動態 36 層，MI250 分離式反向與 Wave64 SwiGLU | 32,768 | 32 × 1 | 8 × 4 | 39.93k | 48.42k | 82.5% |
| FineWeb 動態 36 層，兩平台固定 8 列路由分組 | 32,768 | 32 × 1 | 8 × 4 | 39.99k | 48.31k | 82.8% |
| Qwen3.5-0.8B 動態蒸餾，同微批與詞表分塊 | 4,096 | 2 × 4 | 2 × 4 | 3.51k | 4.48k | 78.3% |
| Qwen3.5-0.8B 動態蒸餾，各自最快的已測設定 | 4,096 | 8 × 1 | 8 × 1 | 7.53k | 7.30k | 103.1% |

固定 26 層的 50.14k 是兩次 MI250 讀數平均，4090 欄用同更新大小測到最快的微批 8。以相同微批 16 對照，4090 兩次平均為 62.78k，比值 79.9%。FineWeb 固定 26 層的 53.78k 取兩顆 GCD 各一次，配置顯存約 29 GiB。動態 36 層在另一顆 GCD 重播已調優的 BLAS 表，峰值配置顯存為 15.55 GiB。[4090 配對記錄](../results/diamondhill-perf/4090/) · [FineWeb 4090 記錄](../results/diamondhill-perf/4090-fineweb/) · [MI250 固定配方複測](../results/diamondhill-perf/rocm/web-training-table-cli-gcd6/done.json) · [MI250 動態配方複測](../results/diamondhill-perf/rocm/web-training-tuned-dynamic8-gcd6/done.json)

Qwen 比較沿用同一份第 36,864 步權重、同一份序列長度 512 的資料、同一 native FLA kernel 以及 BF16。4090 的 micro 2 編譯組初次在詞表權重梯度配置時 OOM，啟用 `PYTORCH_ALLOC_CONF=expandable_segments:True` 後完成。兩平台的微批上限受各自顯存影響。[MI250 Qwen 配對](../results/diamondhill-perf/rocm/qwen-dynamic-study2-gcd6/b2-match-reader-vocab.json) · [4090 Qwen 配對](../results/diamondhill-perf/4090/qwen-b2-compiled-expandable.json)

擴大編譯範圍後，FineWeb 兩邊的吞吐都上升。固定 26 層的實測顯存為 MI250 約 26.13 GiB、4090 約 10.49 GiB。動態 36 層分別為 39.97 GiB 和 14.20 GiB。動態 loss 使用微批內的 Top-k 路由目標，微批大小也是該目標的分組單位。[MI250 FineWeb 配方](../results/diamondhill-perf/rocm/parity-web-regions-gcd4/) · [4090 FineWeb 配方](../results/diamondhill-perf/4090-fineweb/)

## 26 層 Native Reader

模型 197.6M 參數，`d=768`、12Q/3KV、上下文 1,024、詞表 50,257。下表每次更新都是 16,384 tokens。各配置用相同的資料張量與初始權重，差別在微批次、梯度累積與區域編譯。[GCD 6 原始計時與梯度樣本](../results/diamondhill-perf/rocm/native26-matched-16384-gcd6/)

| 微批 × 累積 | 區域編譯 | 單 GCD tokens/s | 峰值配置顯存 |
| --- | --- | ---: | ---: |
| 4 × 4 | 關 | 32.85k | 7.33 GiB |
| 4 × 4 | 開 | 37.96k | 6.78 GiB |
| 8 × 2 | 開 | 44.14k | 9.93 GiB |
| 16 × 1 | 關 | 41.22k | 17.77 GiB |
| 16 × 1 | 開 | 47.98k | 15.54 GiB |

微批 16 加區域編譯，比微批 4 對照快 **1.46×**。首次更新的 CE 差 `1.72e-5`，抽樣梯度相對 L2 差 `1.83%`。GEMM 仍是最大項，編譯版微批 16 一步的 `aten::mm` 約 176 ms，其次是 FlashAttention 前反向合計 67 ms。另以相同微批 4 對照，整步 HIP Graph 30.66k，eager 31.39k。[GCD 6 分項](../results/diamondhill-perf/rocm/native26-matched-16384-gcd6/compiled16.json) · [圖擷取對照](../results/diamondhill-perf/rocm/native26-screen-gcd6/graph.json)

正式原生入口已提供 `--compile-blocks`，可配 `--compile-head`。選項只包裝既有區塊的前向，保留參數與 checkpoint 的鍵名。動態模型的路由目標在每個微批內計算，因此同微批的編譯對照可單獨估計算子收益。[訓練入口](../native_reader_web_train.py)

正式入口在 FineWeb-Edu 的 48 次更新中，各取最後 40 次。固定 26 層從 **32.81k 升到 47.80k tokens/s**。動態 36 層固定微批 8 和每次更新 16,384 tokens，區域編譯從 **24.82k 升到 28.66k tokens/s**，峰值配置顯存從 17.12 降到 15.48 GiB。[FineWeb 訓練紀錄](../results/diamondhill-perf/rocm/web-training-cli-gcd4/)

微批 16 的 TunableOp 表在 GCD 6 產生，在 GCD 4 以原配方、調優表、調優表、原配方交錯。兩次均值為 **47.65k → 50.14k tokens/s**。第一次更新 CE 差 `7.82e-5`，抽樣梯度相對 L2 差 `1.57%`，配置顯存約 15.53 GiB。提高每步 token 數的另兩組為微批 32 的 **51.74k／28.36 GiB** 和微批 48 的 **52.75k／41.18 GiB**。[交錯讀數](../results/diamondhill-perf/rocm/native26-repeat-batch-gcd4/) · [gfx90a TunableOp 表](../results/diamondhill-perf/rocm/native26-tunable16-gcd6/tuning.csv)

每次更新 32,768 tokens 時，微批 16 累積兩次為 **48.37k**，微批 32 為 **51.74k**，加該形狀的 TunableOp 表為 **53.96k tokens/s**。同一快路徑用正式入口讀 FineWeb-Edu，暖機後 24 次更新為 **53.68k tokens/s**。[固定輸入](../results/diamondhill-perf/rocm/native26-tuned32-gcd4/tuned.json) · [實際資料](../results/diamondhill-perf/rocm/web-training-tuned32-gcd4/done.json)

正式入口的 `--tuning-table` 只讀取已存在的 ROCm 調優表，重播時關閉線上調優。相同微批 8 的動態配方在 GCD 4 從 28.72k 升到 30.33k，首次更新 loss 差 `5.34e-5`，抽樣梯度相對 L2 差 `1.48%`。同一表交給 GCD 6，在同一份 FineWeb 資料從 28.66k 的區域編譯對照升到 **30.38k tokens/s**。[固定輸入交叉檢查](../results/diamondhill-perf/rocm/native36-tuned-gcd4/) · [正式訓練入口複測](../results/diamondhill-perf/rocm/web-training-tuned-dynamic8-gcd6/)

`--compile-projections` 把 Writer 正規化、KV 投影、RoPE 和 Reader 正規化納入對應的區域編譯。動態組在微批 16、累積兩次的固定輸入測試由 33.14k 增到 35.61k，首次更新 loss 差 `1.34e-5`。單獨編譯 RMSNorm 的對照為 33.05k，wave64 RMSNorm 為 35.29k，加入 QKV 合併為 35.58k。正式入口選擇擴大編譯範圍，沿用相同的模型與 checkpoint 鍵。在同一 `B=16,T=1024` 固定 26 層剖析中，MI250／4090 的 `aten::mm` 為 175.7／132.7 ms，注意力前反向為 67.3／24.4 ms。[區域編譯對照](../results/diamondhill-perf/rocm/parity-projection-gcd4/) · [MI250 剖析](../results/diamondhill-perf/rocm/native26-matched-16384-gcd6/compiled16.json) · [4090 剖析](../results/diamondhill-perf/4090/native-static16-profile.json)

## TorchTitan Llama

DiamondHill 下載了 TorchTitan `65f9a178`，量測沿用與現有 PyTorch 對接的 `v0.2.2`。獨立模型環境從原始 Llama 模組載入相同 Transformer 與算子，略過資料載入與監控套件的登錄。配置為 26 層、`d=768`、12Q/3KV、上下文 1,024、50,257 詞及綁定詞嵌入，共 199.7M 參數。詞嵌入以標準差 0.02 初始化，CE、優化器和裁切沿用上面的單裝置基準。[TorchTitan 版本](https://github.com/pytorch/torchtitan/tree/73a0e6979dd10b6b1904098eb3c8f62c18ab87ce)

| 微批 | 配方 | 單 GCD tokens/s |
| --- | --- | ---: |
| 8 | eager | 37.74k |
| 8 | 區域編譯 | 43.54k |
| 16 | 區域編譯 | 48.39k |
| 16 | 區域編譯，合併 Gate/Up 投影 | 48.23k |
| 16 | 區域編譯，實數 RoPE | **49.40k** |
| 32 | 區域編譯，實數 RoPE | **53.61k** |

同微批的區域編譯收益約 **15.4%**。合併 Gate/Up 的測量落在未合併配置附近。把相鄰維度的複數 RoPE 改寫成可融合的實數乘加後，微批 16 另快 **2.1%**，首次更新 loss 相差 `2.86e-6`。Native Reader 原本就合併 Gate/Up 並使用實數 RoPE。[TorchTitan 原始計時](../results/diamondhill-perf/rocm/titan26-gcd4-matched/) · [實數 RoPE 讀數](../results/diamondhill-perf/rocm/titan26-rope-gcd4/real-rope.json)

## Qwen3.5-0.8B 蒸餾與窄模型

Qwen 動態組用步數 36,864 的同一份權重與已打包資料，沿用 BF16、Top-64 加尾桶、原生 FLA 和每次更新 4,096 tokens。微批 8、詞表分塊 512 時，Reader 區塊和詞表 loss 同時編譯，單 GCD 複測從 4.58k 升到 **5.17k tokens/s**。同批首次更新 loss 差 `5.13e-6`，對分塊 128 重算參照的抽樣梯度相對 L2 差 `0.80%`。微批 2、累積 4、分塊 256 的同設定對照為 **3.23k → 3.51k tokens/s**。正式入口可獨立使用 `--compile-reader` 與 `--compile-vocab`。[蒸餾入口](../native_reader_qwen35_pilot.py) · [單 GCD 蒸餾記錄](../results/diamondhill-perf/rocm/qwen-dynamic-study2-gcd6/) · [數值複核](../results/diamondhill-perf/rocm/qwen-audit-gcd6/b8-compiled.json)

同一 Qwen 配方移到 GCD 4–7 做 DP4。微批 8、全域 16,384 tokens，每個配置取 32 個暖機後更新。原配方兩次為 17.53k、17.54k，編譯 Reader 與詞表為 **19.57k tokens/s**，約快 **11.6%**。配置的峰值保留顯存由 36.87 增至 38.59 GiB。[Qwen DP4 計時](../results/diamondhill-perf/rocm/qwen-dp4-gcd4567/)

### Qwen 深入調優

微批 8、每步 4,096 tokens。以同一份已訓練權重、同一資料序和 `teacher-boundary` 路由損失量測。MI250 把詞表分塊由 512 拉到 4,096 後從 **5.16k 增到 5.66k**，編譯 Writer 約 **6.08k**，改用 FLA 因果卷積約 **6.65k**。合用卷積與 Writer 編譯為 **7.03k**，再合併兩路學生詞表投影兩次為 **7.26k／7.27k**，最後編譯凍結教師兩次為 **7.533k／7.521k**。4090 的最佳測量也啟用 FLA 因果卷積，分塊 1,024 並使用詞表重算，兩次為 **7.302k／7.304k**。MI250 快路徑的峰值保留顯存 37.78 GiB，4090 為 22.71 GiB。[MI250 算子對照](../results/diamondhill-perf/rocm/parity-qwen-ops/) · [4090 算子對照](../results/diamondhill-perf/4090/qwen-b8-fla-conv-repeat.json)

獨立 BF16 因果卷積對照 PyTorch 的輸出、輸入梯度及權重梯度，相對 L2 誤差為 `4.82e-7`、`4.80e-7`、`4.96e-5`。整組快路徑對分塊 128 重算參照，首次同批 loss 差 `7.58e-5`，抽樣梯度相對 L2 差 2.71%，並核對路由輔助損失回傳 Writer。原始 `aten::convolution_backward` 佔 38.3 ms、`aten::miopen_depthwise_convolution` 佔 13.6 ms。正式入口提供 `--fla-conv --compile-writer --compile-teacher --joint-vocab`，與已驗證的 `--compile-reader --compile-vocab --no-vocab-checkpoint --chunk 4096` 配合。[卷積數值對照](../results/diamondhill-perf/rocm/parity-qwen-ops/fla-conv-audit.json) · [完整配方](../results/diamondhill-perf/rocm/parity-qwen-ops/all-optimized.json) · [原始剖析](../results/diamondhill-perf/rocm/parity-qwen-profile-gcd6/chunk-4096.json)

相同快路徑在 4 個 GCD、每步 16,384 tokens 下取 40 次更新，為 **27.35k tokens/s**，比先前的 19.57k 多 39.8%，以兩次單 GCD 均值計為 90.8% 線性效率。每 rank 峰值保留顯存至多 47.21 GiB。最後一步的完整梯度、權重和 AdamW 動量雜湊在四個 rank 一致。正式訓練入口另完成 4 步與固定 dev 切片的檢查，該短跑略過寫入 checkpoint。[Qwen DP4 吞吐與雜湊](../results/diamondhill-perf/rocm/parity-qwen-optimized-dp4/final.json) · [正式入口短跑](../results/diamondhill-perf/rocm/parity-qwen-production-smoke-gcd6/done.json)

以 pilot 終點、同一打包資料及 4,096 tokens／步，在 HIP 0 重測快路徑，單 GCD 為 **7.47k tokens/s**。另取一次更新剖析，`aten::mm` 約 **280 ms**，FLA Gated DeltaNet 前反向約 **40.6 ms**，教師 `aten::topk` 約 **23.8 ms**。獨立 FLA 算子使用 8×512 列、16 頭、頭寬 128，掃 16／32／64 token 分塊、狀態布局及門控融合。預設 64 的讀數約 **3.06–3.29 ms**，較小的原布局分塊約 **3.58–4.06 ms**，最快替代約 **3.08 ms**。所有有效配置均對照短序列 FP32 遞推，訓練使用原 FLA 配置。[最新剖析](../results/diamondhill-perf/rocm/parity-qwen-fla-chunks/profile-hip0.json) · [FLA 算子與 FP32 參照](../results/diamondhill-perf/rocm/parity-qwen-fla-chunks/operators-hip2.json)

教師直接在 BF16 logits 選 Top-64，再以原先的 FP32 計算正規化、CE 及尾桶。四批共 **16,384** 個真實 token 的有序索引及所有目標分數一致，另通過全等分數及大量並列分數的測例。單算子中位數從 **46.92 降到 39.35 ms**。同一卡上三輪各暖機八步、量 64 步，首尾 FP32 選取 **7,469／7,504**，BF16 選取 **7,609 tokens/s（+1.63%）**。終點完整梯度、權重和 AdamW 動量雜湊一致。正式入口選項為 `--teacher-topk-bf16`，已用 4096-token 詞表分塊完成四步連同存檔和留出評估的核對。另測編譯正規化能把算子縮到約 **19.8 ms**，但近飽和時尾桶 log 機率最大偏差達 **1.74**，因此使用原 FP32 歸約。[整步與算子摘要](../results/diamondhill-perf/rocm/parity-qwen-fla-chunks/summary.json) · [正式入口](../native_reader_qwen35_pilot.py) · [存檔核對](../results/diamondhill-perf/rocm/parity-qwen-fla-chunks/native-smoke/verification.json)

保留 FLA 前向的 WY 表示與遞迴中間值，讓反向讀取原張量。8×512 算子的前反向從 **3.04–3.12 降到 2.62 ms**，輸出及七個梯度一致。追加到 BF16 教師選取後，同一卡 64 步為 **7,662 tokens/s**，兩次未保留的參照為 **7,609／7,614**。完整終點更新雜湊一致，峰值保留顯存多約 **0.57 GiB**。實驗以獨立模組載入固定版本 FLA，現行安裝無需更動。[算子及配對摘要](../results/diamondhill-perf/rocm/parity-qwen-fla-chunks/summary.json) · [獨立 FLA 模組](../results/diamondhill-perf/qwen_fla_retain_probe.py)

學生 KL 反向以逐列係數寫回詞表梯度，另加 Top-64 與金標位置的稀疏修正。8192×248320 算子的前反向從 **38.1 降到約 14.2 ms**，短測保留 BF16 教師選取時從 **7.61k 升到 7.98k tokens/s（+4.89%）**。同一批完整模型比較的首批 loss 一致，抽樣梯度相對 L2 差 **0.366%**。再合用 FLA 前向保留為 **8,027 tokens/s**，同期原配方首尾均值 **7,487**，合計 **+7.21%**。兩個沒有額外單批梯度比較的計時組，峰值保留顯存為 **44.35 → 29.78 GiB**。合用 FLA 前向保留與單用學生 KL 路徑的終點完整更新雜湊一致。[稀疏梯度算子核對](../results/diamondhill-perf/rocm/parity-qwen-fla-chunks/sparse-kl-hip4.json) · [整步比較](../results/diamondhill-perf/rocm/parity-qwen-fla-chunks/summary.json)

從 10 億 token 終點另外以同一 HIP 4、同一資料順序配對，暖機八步後量 256 步，學生 KL 替代為 **7,631 → 7,991 tokens/s（+4.71%）**。獨立對照批的抽樣梯度相對 L2 差為 **0.402%**。共同 65,536-token 保留評估，深／淺路徑 CE 分別差 **+0.00077／+0.00044 nats**，路由 Spearman 差 **+0.00426**。這次比較涵蓋單一終點初始化。學生 KL 和 FLA 保留目前由基準入口載入。[256 步配對及保留集](../results/diamondhill-perf/rocm/parity-qwen-fla-chunks/summary.json)

在 10 億 token 權重重測合用配方，HIP 2 取暖機後 12 步為 **8,037 tokens/s／29.78 GiB**。另追蹤一個已暖機的更新，矩陣乘法聚合約 **278.3 ms**，FLA 的 chunk 前向與反向分別為 **22.2／13.9 ms**，教師 BF16 `topk` 為 **16.4 ms**。這些時間是 profiler 的運算類別聚合，與子核心時間重疊。將 Qwen 的 DeltaNet 兩個小 gate 投影合成一次 GEMM，8×512 的獨立學生投影短測由 **2.294 降到 2.215 ms**，教師投影約持平。另以配對張量測試把梯度裁切放進 fused AdamW，計時未呈現穩定加速。兩項算子測試均保留原訓練入口。[合用配方追蹤](../results/diamondhill-perf/rocm/parity-qwen-fla-chunks/profile-retain-sparse-hip2.json) · [DeltaNet 投影](../results/diamondhill-perf/rocm/parity-qwen-delta-projections/operators.json) · [AdamW 裁切](../results/diamondhill-perf/rocm/parity-qwen-adam-clip/operators.json)

在相同的 10 億 token 學生權重上測兩項改動，兩組各自使用同一顆 GCD、64 個計時更新、同一資料順序和重新初始化的 AdamW。把深、短路徑沿批次維度合併，一次執行共用尾段，由 **8,030 升至 8,128 tokens/s（+1.22%）**。教師 Top-64 保留原選取順序，編譯詞表正規化後，對前 64 項機率總和超過 0.99 的列重算原 FP32 歸約。四批算子中位數由 **39.21 降到 27.29 ms**，16,384 列的 Top-64 索引與順序一致，log 機率最大差 **1.85e-4**，32 列刻意製造的近飽和案例完全一致。64 步整體由 **8,042 升到 8,254 tokens/s（+2.64%）**，峰值保留顯存為 **29.78 → 28.68 GiB**。兩項改動均改變終點更新雜湊，各自的 65,536-token 留出深／淺 CE 絕對差均小於 **0.0006 nats**。[算子與 64 步對照](../results/diamondhill-perf/rocm/parity-qwen-fla-chunks/summary.json)

兩項合用的 128 步相鄰配對為 **8,026 → 8,336 tokens/s（+3.86%）**，峰值保留顯存 **29.78 → 28.63 GiB**。同一批、同一參數的抽樣梯度相對 L2 差 **0.73%**，合用配方到終點的留出深／淺 CE 分別升 **0.00835／0.00952 nats**，Spearman 差 **+0.00060**。相同梯度檢查中，單用尾段合併和教師正規化各差 **0.73%／0.44%**。這些是單一學生初始權重的短續訓評估。[128 步配對與梯度核對](../results/diamondhill-perf/rocm/parity-qwen-fla-chunks/summary.json)

拆回單項各做 128 步。尾段合併為 **8,029 → 8,115 tokens/s（+1.07%）**，留出深／淺 CE 分別升 **0.00428／0.00460 nats**。教師正規化為 **8,026 → 8,232（+2.57%）**，留出深／淺 CE 分別升 **0.00236／0.00243 nats**。單用教師正規化在兩個更新預算都有較高的加速與較小的 128 步 CE 變動。兩項核對均在原先的獨立基準入口執行。[單項長短配對](../results/diamondhill-perf/rocm/parity-qwen-fla-chunks/summary.json)

以原有保留 FLA 中間值和稀疏學生 KL 配方為基準，把凍結教師前向放到獨立 HIP stream，學生前向完成後才等待教師。教師前向重疊為 **8,044 → 8,074 tokens/s（+0.38%）**，峰值保留顯存 **29.78 → 30.26 GiB**。進一步在同一 stream 完成教師詞表投影和 Top-64 目標，為 **8,039 → 8,099（+0.75%）**，峰值保留顯存 **29.78 → 38.20 GiB**。兩組各取暖機後 64 步，在各自同卡比較。首步指標、終點完整梯度、權重及 AdamW 動量雜湊、65,536-token 留出評估均一致。另量 Qwen Gate/Up 併成單 GEMM 的獨立 MLP，4,096 列帶權重轉型為 **3.178 → 3.149 ms**，8,192 列為 **5.442 → 5.586 ms**。這些實作都留在各自的基準入口。[重疊配對](../results/diamondhill-perf/rocm/parity-qwen-fla-chunks/summary.json) · [Qwen MLP 算子](../results/diamondhill-perf/rocm/parity-qwen-mlp-pack/operators-hip2.json)

在有近飽和保護的教師正規化配方上，先提交學生前向，再讓教師 stream 執行有動態索引的目標計算。同卡相鄰配對各取 128 個計時步，為 **8,228 → 8,289 tokens/s（+0.75%）**，峰值保留顯存 **28.68 → 47.17 GiB**。相對同一個有保護的順序配方，首步指標、完整終點梯度、權重、AdamW 動量與 65,536-token 留出評估完全一致。教師正規化本身相對原始 FP32 參照的差異見前段。重疊保留於效能探針。[128 步同卡配對](../results/diamondhill-perf/rocm/parity-qwen-fla-chunks/summary.json)

在 HIP 0 用正式 BF16 矩陣布局掃 248,320 詞的教師及學生詞表 GEMM。四個形狀由前向 4,096／8,192 列、8,192 列輸入梯度及權重梯度組成。預設各為 **17.315／34.562／32.844／31.546 ms**，最快的逐位元一致解法各為 **17.279／34.507／32.591／31.199 ms**。最快的部分非同位元解法各自通過抽樣 FP32 比對。四個形狀的逐位元收益均低於 1.5%，整步沿用預設 hipBLASLt。[詞表 GEMM 掃描](../results/diamondhill-perf/rocm/parity-qwen-fla-chunks/vocab-tuned-hip0.json)

在保留 FLA 中間值的 8×512、16 頭、頭寬 128 前反向，分別改七個 Triton 核心的 wave 數及流水級數，維持原 64-token 分塊。單項候選篩出三個較快且數值一致的設定，合用為 **2.631 ms**，首尾兩個參照為 **2.626／2.595 ms**。合用設定在三組輸入的前向與七項梯度一致。部分較深的流水線超過 gfx90a 的 64 KiB LDS。正式蒸餾沿用 FLA 原排程。[工作群組掃描](../results/diamondhill-perf/rocm/parity-qwen-fla-chunks/fla-schedule-hip0.json) · [重跑入口](../results/diamondhill-perf/rocm/parity-qwen-fla-chunks/reproduce.sh)

### Qwen 微批與路由損失分組

使用 10 億 token 終點學生、同序資料與全新 AdamW，每步固定 8,192 tokens。將兩個 8×512 微批改成一個 16×512 微批，詞表投影與路由損失仍每 4,096 tokens 計算。後者保留兩組獨立的教師收益分位數與加權 BCE 平均。HIP 0 的 32 步配對為 **8,325 → 8,896 tokens/s（+6.86%）**，峰值保留顯存 **29.78 → 40.92 GiB**。在相同 8 列評估布局的 65,536-token 留出集，深／淺 CE 分別增加 **0.00049／0.00032 nats**，路由 Spearman 差 **−0.00150**。終點權重、梯度與動量雜湊有所差異。[同卡配對](../results/diamondhill-perf/rocm/parity-qwen-fla-chunks/summary.json) · [分組實作](../results/diamondhill-perf/qwen_fla_retain_train_probe.py)

另各追蹤一個已暖機更新。GEMM 呼叫 **1,396 → 702 次**，Profiler 合計 **560.8 → 526.9 ms**。FLA chunk 前反向合計 **72.3 → 67.1 ms**，教師 Top-64 仍為兩次、約 **32.6 ms**。吞吐取獨立計時段，兩種微批各量 12 步為 **8,317 → 8,974 tokens/s**。[算子時間摘要](../results/diamondhill-perf/rocm/parity-qwen-fla-chunks/summary.json)

HIP 4 反序量 128 步，**8,294 → 9,018 tokens/s（+8.73%）**，峰值保留顯存 **29.78 → 41.00 GiB**。在同一批與同一份參數上，總 loss 絕對差 **0.000189**，抽樣梯度相對 L2 差 **2.97%**。該輪 16 列組在計時完成後的評估觸及 Dynamo 重編譯上限。各重跑一次並改用共同 eager 評估，兩組各自重現同卡計時所得的完整終點狀態雜湊。相同的 65,536-token 留出集上，深／淺 CE 分別低 **0.00130／0.00165 nats**，路由 Spearman 差 **+0.00066**。吞吐取原同卡配對。[128 步、梯度與 eager 留出讀數](../results/diamondhill-perf/rocm/parity-qwen-fla-chunks/summary.json) · [重編譯日誌](../results/diamondhill-perf/rocm/parity-qwen-fla-chunks/batch-long-hip4.log)

HIP 6 另以每步 **12,288 tokens** 比較 8 列累積三次與 24 列一次，各取 24 步。吞吐 **8,441 → 9,523 tokens/s（+12.81%）**，峰值保留顯存 **29.78 → 52.08 GiB**。留出深／淺 CE 各增加 **0.00121／0.00085 nats**，路由 Spearman 差 **−0.00081**。兩種設定仍按 4,096 tokens 計算詞表和路由目標。[24 列同卡配對](../results/diamondhill-perf/rocm/parity-qwen-fla-chunks/summary.json)

在 HIP 0、單次 24 列微批，兩組從相同終點訓練 128 步，維持 4,096-token 詞表及路由分組並採共同 eager 留出評估。啟用具近飽和回退的教師正規化，吞吐 **9,444 → 9,715 tokens/s（+2.87%）**，峰值保留顯存 **52.08 → 53.48 GiB**，408 次教師詞表計算均走新路徑。65,536-token 留出集的深／淺 CE 差 **+0.000061／+0.001050 nats**，路由 Spearman 差 **+0.00202**。終點梯度、權重與 AdamW 雜湊有差異。另以相反順序各量 64 步，**9,436 → 9,695 tokens/s（+2.74%）**，深／淺留出 CE 差 **−0.00055／−0.00052 nats**。[128 步、反序與留出讀數](../results/diamondhill-perf/rocm/parity-qwen-fla-chunks/summary.json)

在同一顆 GCD 的 24 列、近飽和回退配方上，各計時 48 步。合併深淺路徑的尾段後，吞吐 **9,698.5 → 9,716.7 tokens/s（+0.19%）**，峰值保留顯存 **53.48 → 53.53 GiB**，深／淺留出 CE 差 **+0.00031／−0.00045 nats**。沿用分開執行的尾段。[整步配對及留出讀數](../results/diamondhill-perf/rocm/parity-qwen-fla-chunks/summary.json)

以 24 列回退配方追蹤一個已暖機更新，獨立計時段每步 **1,264.9 ms**。Profiler 的矩陣乘法合計 **763.3 ms**，FLA chunk 前反向 **61.0／38.1 ms**，教師 Top-64 **48.7 ms**。各算子標籤可包含子核心時間。另用 Wave64 向量化讀寫，將學生詞表密集梯度的 8,192／16,384 列算子由 **6.828 → 6.583／13.628 → 13.162 ms**。兩種形狀的完整 BF16 梯度逐位元一致，使用 64 位元列起址。按每步三塊 8,192 列估計約省 **0.74 ms**，此項保留於算子測試。[單步追蹤](../results/diamondhill-perf/rocm/parity-qwen-fla-chunks/batch24-guarded-profile-hip0.json) · [詞表梯度算子](../results/diamondhill-perf/rocm/parity-qwen-fla-chunks/dense-gradient-layout-hip0.json)

維持 16 列微批，在 HIP 4 把教師詞表分塊從 4,096 改成 8,192 tokens，學生合計 16,384 列 logits。24 步配對為 **9,006 → 9,090 tokens/s（+0.93%）**，峰值保留顯存 **40.91 → 46.62 GiB**。深／淺留出 CE 差 **−0.00220／−0.00277 nats**，終點雜湊有所差異。大型詞表超過 32 位元元素索引範圍，梯度核心改用 64 位元列偏移。用同一批 logits 和固定的逐列係數，正、反向 KL 的完整 BF16 梯度皆與兩塊 8,192 列的窄索引結果逐位元相同。初次索引檢查在兩種批量分別編譯係數歸約並出現位元差，固定係數後才隔離索引本身。[分塊配對](../results/diamondhill-perf/rocm/parity-qwen-fla-chunks/summary.json) · [完整索引驗證](../results/diamondhill-perf/rocm/parity-qwen-fla-chunks/sparse-kl-wide-hip4.json)

改用 24 列微批時，保持每步 12,288 tokens 與 4,096-token 路由分組，只將詞表分塊 **4,096 → 6,144**。HIP 0 各量 32 步，為 **9,713 → 9,329 tokens/s（−3.95%）**，峰值保留顯存 **53.48 → 53.16 GiB**。留出深／淺 CE 差 **+0.00020／−0.00011 nats**。HIP 6 分別追蹤一個更新，矩陣乘法由 **758.3 增至 813.3 ms**，Top-64 雖少一次呼叫，總時間仍約 **48.6／48.7 ms**。12,288 列的學生 BF16 梯度用相同逐列係數，與拆成兩段的窄索引結果逐位元一致。初次啟動沿用舊腳本而未更動分塊，表列為核對過實參的重跑。保留 4,096 詞表分塊。[整步、單步追蹤與索引驗證](../results/diamondhill-perf/rocm/parity-qwen-fla-chunks/summary.json)

在正式蒸餾的 24×512 FLA 形狀重掃七個核心。輸出核心採用 BK／BV 64、4 waves、1 級流水後，單次 FLA 前反向由 **6.825–6.844 降至 6.686 ms**。兩個 24 列隨機批與一個 12 列批的輸出及七項梯度均相同。[24 列 FLA 掃描](../results/diamondhill-perf/rocm/parity-qwen-fla-chunks/batch24-fla-schedule-hip4.json) · [重跑探針](../results/diamondhill-perf/qwen_fla_schedule_probe.py)

同一 HIP 4 上先量候選，再量參照，各取暖機後 48 步。吞吐 **9,695 → 9,717 tokens/s（+0.23%）**，峰值保留顯存同為 **53.48 GiB**。首步指標、終點完整梯度、模型權重和 AdamW 動量、65,536-token 留出評估全數相同。此排程保留為實驗旗標。[同卡整步配對](../results/diamondhill-perf/rocm/parity-qwen-fla-chunks/summary.json) · [排程載入](../results/diamondhill-perf/qwen_fla_retain_train_probe.py)

6,144-token 分塊的主要差異出在 12,288 列學生詞表的輸入梯度。預設 GEMM 為 **75.30 ms**，hipBLASLt 解法 2734 為 **46.81 ms**。兩者抽樣 FP32 相對 L2 約 **0.164%**，BF16 輸出有位元差異。單獨換該解法後，HIP 0 的 32 步配對為 **9,340 → 9,740 tokens/s（+4.28%）**，峰值保留顯存 **53.16 → 53.19 GiB**，深／淺留出 CE 差 **+0.00018／+0.00057 nats**。新解法保留為寬分塊的對照。[GEMM 掃描](../results/diamondhill-perf/rocm/parity-qwen-fla-chunks/vocab6144-tuned-hip0.json) · [單形狀調優表](../results/diamondhill-perf/rocm/parity-qwen-fla-chunks/vocab6144-dx-trial.csv) · [整步配對](../results/diamondhill-perf/rocm/parity-qwen-fla-chunks/summary.json)

4,096 列的 BF16 教師 Top-64 先用詞表前 8,192 項的第 64 名當下界，再掃全詞表並暫存符合下界的項目。超過暫存容量的列走完整選取。原先讓所有截止點同分的列回退，三批各約 **64%–65%** 回退，總時間約 **16.4–16.9 ms**。改在暫存區按原詞表索引處理同分後，三批合計 **12,288／12,288** 列的索引及順序與原版相同，只有 **6 列**因容量回退，算子由 **16.07–16.57 降至 3.92–3.99 ms**。算子測試也覆蓋重複值、正負零、NaN 與候選溢位。[算子比較](../results/diamondhill-perf/rocm/parity-qwen-fla-chunks/teacher-screened-native-hip0.json) · [PyTorch ROCm 選取實作](https://github.com/pytorch/pytorch/blob/main/aten/src/ATen/native/cuda/TensorTopK.cu)

沿用 24 列微批、4,096-token 分塊和近飽和回退，在 HIP 4 和 HIP 6 以相反順序各取暖機後 64 步。整步吞吐分別為 **9,705 → 9,997 tokens/s（+3.01%）** 和 **9,738 → 10,029（+2.99%）**。兩組的首步指標、終點完整梯度、模型權重、AdamW 動量及 65,536-token 留出評估全部一致，各確認 216 次新選取分派。峰值保留顯存由 **53.48 增至 53.52 GiB**。正式入口可選 `--teacher-topk-bf16 --teacher-topk-screened`。新路徑使用已驗證的詞表形狀和 PyTorch 版本，其餘情況交給 PyTorch。正式入口四步對照的模型、AdamW 狀態及評估一致。[64 步同卡配對](../results/diamondhill-perf/rocm/parity-qwen-fla-chunks/summary.json) · [蒸餾入口](../native_reader_qwen35_pilot.py) · [候選篩選](../native_reader_qwen_teacher_topk.py)

### 6,144-token 詞表分塊與教師選取

同一份 10 億 token 學生權重，固定每更新 12,288 tokens 和 4,096-token 路由損失分組。6,144-token 分塊搭配學生 `dX` 解法 2734 和教師篩選後，兩顆 GCD 各量暖機後 48 步，兩種配置以相反順序執行。相對已篩選的 4,096-token 配方，HIP 0 為 **9,972 → 10,050 tokens/s（+0.78%）**，HIP 6 為 **10,017 → 10,096（+0.79%）**。峰值保留顯存 **53.52 → 53.25 GiB**。跨分塊的終點狀態有位元差，65,536-token 留出集深／淺 CE 差 **+0.00105／+0.00093 nats**，路由 Spearman 差 **−0.00153**。這個配對同時改動詞表分塊和學生輸入梯度解法。[HIP 0](../results/diamondhill-perf/rocm/parity-qwen-fla-chunks/batch24-screen-width-wide-hip0.json) · [HIP 6](../results/diamondhill-perf/rocm/parity-qwen-fla-chunks/batch24-screen-width-wide-hip6.json) · [重跑命令](../results/diamondhill-perf/rocm/parity-qwen-fla-chunks/screened-width-pair.sh)

固定 6,144-token 分塊和學生 `dX` 解法，只切換教師候選篩選，HIP 6 為 **9,795 → 10,096 tokens/s（+3.08%）**。首步指標、終點完整梯度、權重、AdamW 動量與留出評估均逐位元一致。操作測試的三批 **18,432／18,432** 列索引與順序相同，其中 16 列走容量回退。Top-64 由 **24.53–24.73 降至 5.78–5.88 ms**。測速首輪讀到舊 32 位元學生詞表索引，12,288 列的梯度寫入越界。重跑以已驗證的 64 位元版本載入，失敗輪未計入。[固定分塊對照](../results/diamondhill-perf/rocm/parity-qwen-fla-chunks/batch24-screen-width-wide-control-hip6.json) · [算子驗證](../results/diamondhill-perf/rocm/parity-qwen-fla-chunks/teacher-screened-6144-hip0.json)

在 HIP 4 將每更新的三塊 4,096 tokens 改為一塊 8,192 和一塊 4,096，吞吐 **9,987 → 10,067 tokens/s（+0.80%）**，峰值保留顯存 **53.52 → 56.11 GiB**。8,192 列的三批 Top-64 共 **24,576／24,576** 列索引與順序一致，由 **32.11–32.62 降至 7.37–7.54 ms**。8,192-token 配置的吞吐改善和 6,144-token 相近，且需額外約 2.6 GiB，保留在基準入口。[8,192＋4,096 整步](../results/diamondhill-perf/rocm/parity-qwen-fla-chunks/batch24-screen-width-wider-hip4.json) · [4,096 同卡基準](../results/diamondhill-perf/rocm/parity-qwen-fla-chunks/batch24-screen-width-narrow-hip4.json) · [8,192 列算子](../results/diamondhill-perf/rocm/parity-qwen-fla-chunks/teacher-screened-8192-hip2.json)

另重播 16,384 列學生詞表的三項 GEMM。前向及 `dX` 的逐位元一致候選最多快 **0.45%**。`dW` 最快候選為 **63.56 → 60.55 ms**，抽樣 FP32 檢查通過，BF16 輸出有位元差。該解法每更新可省約 3 ms 的算子時間，判斷 8,192-token 分塊時不計入。[hipBLASLt 掃描](../results/diamondhill-perf/rocm/parity-qwen-fla-chunks/vocab8192-tuned-hip6.json)

正式蒸餾入口支援 `--chunk 6144 --teacher-topk-bf16 --teacher-topk-screened`。HIP 0 的四步測試以正式入口比較同分塊的標準與篩選 Top-64，模型參數、AdamW 完整狀態、訓練指標及驗證輸出全部相同。整步吞吐仍採上面的 48 步基準。[正式入口驗證](../results/diamondhill-perf/rocm/parity-qwen-fla-chunks/native-screened-smoke-hip0-chunk6144/verification.json) · [程式入口](../native_reader_qwen35_pilot.py)

### Qwen 的 12,288-token 投影調優

在 HIP 4 掃 21 種 Qwen3.5-0.8B 投影方向，每種至多 160 個 hipBLASLt 解法。保留八個較快且 BF16 輸出逐位元相同的反向投影，其中注意力輸出投影的輸入梯度由 **456 → 420 µs**，Gated DeltaNet QKV 輸入梯度由 **1,178 → 1,143 µs**，FFN Gate／Up 輸入梯度由 **716 → 681 µs**。原有 6,144-token 詞表分塊與 `dX` 調優不變。[算子掃描](../results/diamondhill-perf/rocm/parity-qwen-fla-chunks/qwen-projections-hip4.json) · [調優表](../results/diamondhill-perf/rocm/parity-qwen-fla-chunks/qwen-projections-hip4.csv)

同一張 HIP 4、同一份十億 token 學生終點、8 步暖機後取 48 步，原配方先跑為 **10,032 → 10,113 tokens/s（+0.82%）**，反序為 **10,060 → 10,101（+0.41%）**。四次執行的首步指標、終點完整梯度、權重、AdamW 動量和 65,536-token 留出評估均相同。峰值保留顯存維持 **53.25 GiB**。每更新維持 12,288 tokens 和 4,096-token 路由分組。[兩次配對](../results/diamondhill-perf/rocm/parity-qwen-fla-chunks/summary.json) · [重跑入口](../results/diamondhill-perf/rocm/parity-qwen-fla-chunks/projection-pair.sh)

HIP 6 擴掃至每方向 480 個解法，再用原調優表重播，額外通過篩選的是 K/V 前向，約 **123 → 117 µs**，保留為算子資料。重播首次載入缺少比較選項的舊模組，修正模組路徑後完成。另獨立比較 12,288 列的 Gate／Up 合併，含反向的單次 FFN 為 **7.79 → 8.04 ms**，凍結教師的配對同樣未加速。[擴掃及重播](../results/diamondhill-perf/rocm/parity-qwen-fla-chunks/qwen-projections-merge-hip6.json) · [FFN 合併](../results/diamondhill-perf/rocm/parity-qwen-fla-chunks/qwen-mlp-12288-hip4.json)

同一調優表、12,288 列的 Gated DeltaNet 投影重播中，只合併兩個 16 欄 gate，學生前反向由 **5.64 降到 5.48 ms**，輸入梯度相對 L2 差 **0.0147%**。只合併兩個大投影 QKV／Z 則約 **6.17 ms**，合併全部投影約 **5.90 ms**。凍結教師只合併兩個 gate 並預排權重為 **1.84 → 1.81 ms**，預排與同一合併配置的即時打包輸出相同。這些讀數是投影算子獨立計時。[Gated DeltaNet 投影](../results/diamondhill-perf/rocm/parity-qwen-delta-projections/tuned-12288-hip4.json) · [重跑入口](../results/diamondhill-perf/rocm/parity-qwen-delta-projections/reproduce.sh)

線上蒸餾另在 HIP 4 固定每更新 **16,384 tokens** 與 4,096-token 詞表分塊，使用可擴展分段配置器，以相同資料比較兩次 16 列和一次 32 列。24 個計時更新為 **9,660 → 10,119 tokens/s（+4.75%）**，峰值保留顯存 **42.92 → 61.37 GiB**。65,536-token 留出集深、淺 CE 分別增加 **0.00024／0.00027 nats**，終點有位元差。此處批量與 24 列實驗不同，兩種設定各自報告。[整步比較](../results/diamondhill-perf/rocm/parity-qwen-fla-chunks/summary.json)

### 離線 CoT 蒸餾的遮罩詞表損失

用 SHA-256 一致的 B8／T512 mock，在 HIP 6 通過原生 BF16 詞表 loss 和反向，分別覆蓋 512 個有效位置及 71-token 尾塊。另用 FP32 主權重與 BF16 投影重播 1,095 個有效位置，包含 **241 個**金標落在教師 Top-64 之外的位置，所有配置的遮罩外隱藏梯度為零。[Mock 規格](../results/qwen35-math-cot-mock/v1/README.md) · [GPU 完整塊](../results/diamondhill-perf/rocm/parity-qwen-math-cot-head/mock-full-hip6.log) · [GPU 尾塊](../results/diamondhill-perf/rocm/parity-qwen-math-cot-head/mock-tail-hip6.log)

| 有效位置 | 兩路分開編譯，分塊 512 | 兩路合併編譯，單塊 | 前反向耗時降幅 |
| --- | ---: | ---: | ---: |
| 512 | 25.47 ms | 24.44 ms | 4.0% |
| 71 | 13.65 ms | 7.78 ms | 43.0% |
| 1,095 | 69.12 ms | 46.66 ms | 32.5% |

1,095 位置的合併投影相對 eager 分開計算，逐 token CE／KL 最大差 **1.91e-6／4.77e-7 nats**，路由目標最大差 **1.10e-5 nats**，共享 LM head 梯度相對 L2 差 **0.286%**。計時範圍涵蓋按遮罩抽取、詞表投影、兩路損失與反向，使用合成隱藏狀態。兩路合併和單塊會改變共享梯度的加總與 BF16 捨入。單塊的新增配置峰值為 **5.55 GiB**；若需較低顯存，合併分塊的稀疏梯度寫回為 **58.69 ms／3.33 GiB**。[整個 mock 配對](../results/diamondhill-perf/rocm/parity-qwen-math-cot-head/packed-hip6.json) · [重跑入口](../results/diamondhill-perf/rocm/parity-qwen-math-cot-head/reproduce.sh)

以同一合併投影重播八種有效位置數，範圍 **71–1,095**。靜態形狀、動態列數和補到 128 的倍數各產生 **8／1／4** 張 Dynamo 圖，1,095 位置的暖機後前反向各為 **46.76／50.23／47.21 ms**。以相同合併方式的 eager 為參照，三種方式的 loss 最大絕對差均約 **4.77e-7**；動態形狀和 128 分桶的共享 head 梯度最大相對 L2 差分別為 **8.31e-6／4.56e-5**。分桶只用有效位置歸約，填充列的詞表輸出在組合 loss 前裁掉。[可變形狀讀數](../results/diamondhill-perf/rocm/parity-qwen-math-cot-head/ragged-hip6.json)

離線入口已用 mmap mock 接通完整模型，從 scale-1b 權重完成動態、固定 18 層與動態 DP2 的更新，固定 18 層也完成第 4→6 步續訓。兩個 rank 各累積兩個微批的獨立梯度稽核，在 **520／775** 個有效 token 上使用全域分母 **1,295**。固定路徑與串行參照完全相等，動態路徑的最大絕對梯度差為 **1.86e-9**。[整步與梯度稽核](../results/diamondhill-perf/rocm/parity-qwen-cached-train/summary.json) · [快取格式](qwen35-reader-pilot.md#離線-cot-蒸餾)

固定 18 層使用本次續訓入口跑 `4+2` 步與連跑六步的 checkpoint，權重、AdamW 狀態與設計欄位逐位元相符。線上教師入口另完成一個 512-token 更新，沿用線上教師 CE 評估。[續訓等價性](../results/diamondhill-perf/rocm/parity-qwen-cached-train/resume-equivalence.json) · [線上回歸](../results/diamondhill-perf/rocm/parity-qwen-cached-train/online-smoke/done.json)

在相同 B8／T512 mmap mock、相同動態起始權重及資料順序上，比較 512 分塊分開投影與 1,536 分塊合併投影。兩顆 GCD 各暖機八步後量 16 步，執行順序相反。HIP 4 有效 token 吞吐 **3,241 → 3,446 tokens/s（+6.33%）**，HIP 6 為 **3,230 → 3,450（+6.82%）**。每次計時皆含 17,520 個有效位置，峰值保留顯存為 **22.29 → 22.16 GiB**。兩種配置首步 loss 差 **9.54e-7**。測速包含整個學生更新和 mmap 讀取，資料為合成 fixture。[訓練配對](../results/diamondhill-perf/rocm/parity-qwen-cached-train/summary.json)

### 離線 CoT 的 9B 快取與右側裁切

從 Round 2 已驗證的 train 解答獨立抽取 256 條訓練、64 條開發，題號互斥。Qwen3.5-9B 用 BF16 全詞表投影產出 **42,213** 個監督位置的 Top-64 和尾桶，打分 **49.3 秒**，另花 **21.4 秒**載入模型，峰值保留顯存 **21.17 GiB**。用原生模型入口重算八個位置，再用 FP64 驗證分布，Top-64 與尾桶 log 機率的最大絕對差分別為 **8.28e-7／1.27e-6**。正式 v2 全量快取仍待交接。[打分紀錄](../results/diamondhill-perf/rocm/parity-qwen-cot-real/cache/scoring.json) · [原生模型核對](../results/diamondhill-perf/rocm/parity-qwen-cot-real/cache/teacher-audit.json)

從同一份動態 scale-1b 權重起步，沿用相同 B8 微批和資料順序。每組取暖機後 16 次完整更新，吞吐以實際監督位置計算。

| 同 GCD 配對 | 有效 token/s | 提升 | 峰值保留顯存 |
| --- | ---: | ---: | ---: |
| HIP 4，512 分開投影 → 1,536 合併投影 | 3,107 → 3,294 | 6.0% | 22.30 → 22.24 GiB |
| HIP 6，合併投影固定 T512 → 依微批裁切至 128 的倍數 | 3,263 → 3,825 | 17.2% | 22.65 → 22.09 GiB |

裁切配對少算 **23.4%** 的上下文位置，兩邊各有 **16,353** 個監督位置。逐批核對金標、EOS、教師 ID 和 log 機率均相同。使用同一權重測 T384／T256 時，完整梯度相對 L2 差為 **1.72%／1.77%**，超過路由收益分位數的標籤變動 **8/1,064／14/1,104**。裁切維持選用設定。上述吞吐排除首次編譯及最後評估和存檔。不同形狀的初次編譯使這次 48 步短跑整體耗時增加，增益以暖機後為準。[吞吐配對](../results/diamondhill-perf/rocm/parity-qwen-cot-real/summary.json) · [索引核對](../results/diamondhill-perf/rocm/parity-qwen-cot-real/alignment.json) · [BF16 梯度核對](../results/diamondhill-perf/rocm/parity-qwen-cot-real/trim-gradients.json)

在同一快取抽取不同上下文寬度的兩 rank 微批，用小型模型核對有效位置的全域分母。各 rank 有 **483／581** 個監督位置，總共處理 **2,304** 個上下文位置。固定路徑梯度和串行參照完全相同，雙路徑的最大絕對差是 **3.73e-9**。完整 Qwen 動態學生以每 rank B8、128 倍數裁切完成四步，共處理 **8,156** 個監督位置和 **24,576** 個上下文位置。[DP2 歸一化稽核](../results/diamondhill-perf/rocm/parity-qwen-cot-real/normalization.json) · [完整學生短跑](../results/diamondhill-perf/rocm/parity-qwen-cot-real/trim-dp2/done.json)

#### 只計算受監督的 Reader 查詢

Writer 仍處理 B8／T512 的完整序列。兩條 Reader 路徑各自打包解答及 EOS 的預測位置，一起讀取 Writer 的 KV。每列查詢都是該列有效 KV 的尾段。這一節的 4090 結果使用右下對齊的變長 FlashAttention。留出評估沿用完整 Reader。用 9B 教師為另一批 128 條訓練及 32 條開發解答打分，逐批比對金標和教師分布，並驗證使用或關閉右側裁切時的查詢位置。[位置稽核](../results/diamondhill-perf/4090/qwen-cot-packed-reader/packed-layout.json) · [資料來源](../results/diamondhill-perf/4090/qwen-cot-packed-reader/slice.json)

DiamondHill SSH 逾時期間，用本機同一張 4090、相同 scale-1b 權重、512 詞表分塊及詞表重算比較。兩種順序各量 48 步、取步 17–48，完整訓練吞吐從 **4,286 → 5,028** 及 **4,284 → 4,997 有效 token/s（+17.3%／+16.7%）**。保留顯存 **20.06 → 17.83 GiB**，每條路徑的查詢位置少 **73.2%**。兩個實際微批的完整梯度相對 L2 差約 **1.06–1.07%**，深度收益跨過路由分位數的標籤分別變動 **16/1,174／10/940**。短跑開發分數在兩次配對的方向不同。[4090 反序配對](../results/diamondhill-perf/4090/qwen-cot-packed-reader/summary.json) · [完整梯度](../results/diamondhill-perf/4090/qwen-cot-packed-reader/gradients.json)

gfx90a 的 ROCm 變長核心對不等長的 Q/K 採左上因果遮罩。直接送入尾段查詢，對正確右下遮罩的輸出相對 L2 差為 **261%**，對左上遮罩則為 **0.18%**。修正路徑只在注意力入口把查詢填到各列原位置，使 Q/K 等長，再取回有效輸出。對正確遮罩的輸出及所有 Q/K/V 梯度相對 L2 差均低於 **0.27%**。[原生遮罩核對](../results/diamondhill-perf/rocm/parity-qwen-cot-packed-reader/causal-alignment.log) · [修正後算子稽核](../results/diamondhill-perf/rocm/parity-qwen-cot-packed-reader/padded-varlen.json)

用原 DiamondHill 的 320 條快取，在 HIP 6 反序各量 48 步，取第 33–48 步，吞吐為 **3,231 → 4,059** 與 **3,218 → 4,068 有效 token/s（+25.6%／+26.4%）**。峰值保留顯存約 **22.65 → 20.78 GiB**。暖機計時窗內每條路徑的投影與 FFN 處理 **16,353／65,536** 個位置，注意力補齊後處理 **29,622／65,536** 個查詢。相同權重雜湊、快取、B8／T512 及 1,536 詞表分塊在 4090 為 **5,395 有效 token/s**，單 GCD 在此工作量達到 **75.2–75.4%**。兩個真實微批的完整模型梯度相對 L2 差為 **0.75%／1.07%**，路由標籤變動 **6/1,064／4/910**。`--cached-pack-reader` 保留為選用，長跑品質待驗證。[跨裝置與反序配對](../results/diamondhill-perf/rocm/parity-qwen-cot-packed-reader/summary.json) · [快取位置核對](../results/diamondhill-perf/rocm/parity-qwen-cot-packed-reader/real-query-counts.json) · [完整梯度核對](../results/diamondhill-perf/rocm/parity-qwen-cot-packed-reader/pack-gradients.json) · [重跑入口](../results/diamondhill-perf/rocm/parity-qwen-cot-real/reproduce.sh)

同一打包配置已在 HIP 4／5 上完成 DP2 四步，兩個 rank 各用 B8，累積 **8,156** 個監督位置。從首步開始計時的首次執行約 **157 秒**，包含各 rank 的形狀編譯。此四步只驗證訓練路徑與全域計數。[DP2 短跑](../results/diamondhill-perf/rocm/parity-qwen-cot-packed-reader/pack-dp2/done.json) · [逐步紀錄](../results/diamondhill-perf/rocm/parity-qwen-cot-packed-reader/pack-dp2/curve.jsonl)

#### Writer 裁切與較大的實體微批

在同一批 9B 快取上，以 HIP 6 反序各量 48 步，固定 B8、`--cached-pack-reader`，只加 `--cached-trim-multiple 128`。暖機後 **4,057 → 4,481** 與 **4,054 → 4,445 有效 token/s（+10.5%／+9.7%）**，保留顯存約 **20.78 → 20.11 GiB**。每個計時窗口的 Writer 位置仍從 **65,536 降到 50,176**，Reader 端保留同一組查詢。兩個真實微批的完整 BF16 梯度相對 L2 差為 **1.66%／1.64%**。[同卡反序配對](../results/diamondhill-perf/rocm/parity-qwen-cot-pack-trim/summary.json) · [完整梯度](../results/diamondhill-perf/rocm/parity-qwen-cot-pack-trim/pack-trim-gradients.json)

維持單 GCD、每次更新 16 列、相同 token 與教師資料順序，將 B8 累積兩次改為 B16 一次。`--cached-loss-group-rows 8` 讓詞表分塊及路由分位數沿用原 B8 邊界，並按各組的監督位置數加權。HIP 4 反序各量 48 步，暖機後為 **4,984 → 5,604** 及 **4,987 → 5,309（+12.4%／+6.5%）**，兩次 B16 的中位步時為 **372／375 ms**。保留顯存約 **22.8 → 26.4 GiB**。兩個真實微批的完整 BF16 梯度相對 L2 差為 **1.29%／1.62%**。另用小型 FP32 模型重播兩批不等長的監督位置，分組路由量完全相同，梯度最大絕對差 **8.94e-8**。[同卡反序配對](../results/diamondhill-perf/rocm/parity-qwen-cot-merged/summary.json) · [完整模型梯度](../results/diamondhill-perf/rocm/parity-qwen-cot-merged/merged-gradients.json) · [FP32 歸一化稽核](../results/diamondhill-perf/rocm/parity-qwen-cot-merged/fp32-group-normalization.json)

同樣每次更新 16 列，單張 4090 用 B8×2、相同權重與快取、1,536 有效位置詞表分塊，達 **6,071 有效 token/s**。MI250 單 GCD 用 B16 達此速度的 **87.4–92.3%**。CUDA 與 ROCm 各用其正確的變長注意力路徑。4090 的物理 B16 試跑遇到同卡其他程序佔用約 3.2 GiB，原本詞表配置及重算配置皆因顯存不足退出。B8×2 的數字取空卡並監控其他程序的有效跑次。[每次更新 16 列的跨裝置配對](../results/diamondhill-perf/rocm/parity-qwen-cot-merged/matched-4090.json)

用相同快取把每次更新固定為 32 列，在 HIP 6 比較 B16×2 與 B32×1，兩臂都保持 B8 損失分組。反序各量 32 步，取第 17–32 步，為 **5,882 → 6,317** 與 **5,883 → 6,334 有效 token/s（+7.4%／+7.7%）**。峰值保留顯存 **27.61 → 37.80 GiB**。B32 首輪深／淺留出 CE 比 B16×2 各高約 **0.0052／0.0058 nats**。單張 4090 用 B8×4 跑相同的 32 列更新為 **7,373 有效 token/s**，MI250 的 B32 達此速度的 **85.7–85.9%**。[每次更新 32 列的同卡配對](../results/diamondhill-perf/rocm/parity-qwen-cot-b32/summary.json) · [跨裝置配對](../results/diamondhill-perf/rocm/parity-qwen-cot-b32/matched-4090.json)

在 B8 的合用配置擷取三次暖機更新。GPU 核心忙碌約 **215 ms／步**，其中矩陣乘法約 **97 ms**，fused AdamW **23.8 ms**，梯度裁切 **13.1 ms**，FLA 特徵運算與 FlashAttention 約 **18.2／15.7 ms**。分類依核心名稱與 ROCTx 區段，可能含同模組的子運算，吞吐採獨立反序配對。[核心摘要](../results/diamondhill-perf/rocm/parity-qwen-cot-pack-trim/profile.json) · [原始追蹤](../results/diamondhill-perf/rocm/parity-qwen-cot-pack-trim/rocprof-trace.tar.gz)

#### 合併詞表分塊與稀疏梯度

在 HIP 6 的 B32 配方，加 `--cached-merge-vocab --chunk 2304`，只讓詞表投影跨過 B8 邊界。路由收益的分位數和權重維持 B8 分組。反序各取暖機後 16 步為 **6,330 → 6,536** 及 **6,334 → 6,552 有效 token/s（+3.2%／+3.4%）**。兩個真實微批的完整梯度相對 L2 差 **0.34–0.37%**，路由標籤一致。小型 FP32 參照的總 loss 與路由收益一致，梯度最大絕對差 **1.49e-8**。[反序配對](../results/diamondhill-perf/rocm/parity-qwen-cot-vocab-merge/summary.json) · [完整梯度](../results/diamondhill-perf/rocm/parity-qwen-cot-vocab-merge/merge-gradients.json) · [FP32 核對](../results/diamondhill-perf/rocm/parity-qwen-cot-vocab-merge/fp32-chunk-parity.json)

在 HIP 0 把合併詞表分塊擴至 4,096 個有效位置。反序各取暖機後 16 步為 **6,547 → 6,709** 與 **6,550 → 6,695 有效 token/s（+2.5%／+2.2%）**，峰值保留顯存由 **40.74 增至 49.59 GiB**。4,096 分塊與原 B8 詞表分組相比，完整梯度相對 L2 差 **0.35–0.36%**，兩個微批的路由標籤一致。相同 32 列更新的 4090 B8×4 為 **7,373 有效 token/s**，其 128 個微批最多只有 1,369 個有效位置，均可在 1,536 與 4,096 配置一次投影。MI250 的合併 4,096 配方達其 **90.8–91.0%**。[分塊反序配對](../results/diamondhill-perf/rocm/parity-qwen-cot-vocab-width/summary.json) · [數值稽核](../results/diamondhill-perf/rocm/parity-qwen-cot-vocab-width/merge-4096-gradients.json) · [跨裝置配對](../results/diamondhill-perf/rocm/parity-qwen-cot-vocab-width/matched-4090.json)

比較更大微批時，固定每更新 96 列。由於快取有 256 條訓練解答，原本按實體微批切分會在第 3 個更新開始讀到不同列，首輪排除。兩邊加 `--cached-align-epoch-updates`，逐更新核對 24 次列序一致，涵蓋 256 條原始解答。HIP 4 由 B32×3 改成 B48×2，為 **6,557 → 6,683 有效 token/s（+1.9%）**，峰值保留顯存 **42.68 → 54.09 GiB**。這次配對只切換實體微批與累積次數，詞表仍依 B8 分組。[epoch 列序稽核](../results/diamondhill-perf/rocm/parity-qwen-cot-b48-aligned/epoch-alignment.json) · [對齊後配對](../results/diamondhill-perf/rocm/parity-qwen-cot-b48-aligned/summary.json)

在 HIP 6 的 B32 合併 4,096 配方，將詞表反向改為逐列稠密係數與稀疏位置修正。相同快取、權重與每次更新的監督位置下，兩個執行順序取第 17–32 步，得到 **6,727 → 7,036** 與 **6,704 → 7,023 有效 token/s（+4.59%／+4.76%）**。峰值保留顯存由 **49.59 降至 38.26 GiB**，吞吐相當於同資料 4090 B8×4 參照的 **95.25–95.43%**。兩個真實 B32 微批的 loss 與有向路由標籤一致，完整 BF16 梯度相對 L2 差 **0.309–0.319%**。兩個執行順序的 32 步終點皆重現深路徑開發 CE **1.48165 → 1.48822**、淺路徑 **1.60145 → 1.60606 nats**。稀疏反向維持實驗入口，仍需長跑驗證。[同卡反序配對](../results/diamondhill-perf/rocm/parity-qwen-cot-sparse-vocab/summary.json) · [跨裝置配對](../results/diamondhill-perf/rocm/parity-qwen-cot-sparse-vocab/matched-4090.json) · [完整梯度](../results/diamondhill-perf/rocm/parity-qwen-cot-sparse-vocab/sparse-gradients.json)

將同一組對照延至 128 步，用全部 64 條開發解答，稀疏反向為 **6,738 → 7,015 有效 token/s（+4.11%）**。深路徑開發 CE **1.50013 → 1.53479**，淺路徑 **1.63914 → 1.63356 nats**。這 128 步會重複取用速度測試的 256 條訓練解答，正式入口維持原版詞表反向。另取稀疏配方的三個暖機更新追蹤，GEMM 共 **314–327 ms**，約佔 GPU 核心時間的 **56%**。[128 步對照](../results/diamondhill-perf/rocm/parity-qwen-cot-v2/validation/summary.json) · [核心時間線](../results/diamondhill-perf/rocm/parity-qwen-cot-v2/profile/timeline.json)

在稀疏反向 B32 上把 Writer 右側裁切的對齊從 128 改為 32，計時窗口的 Writer 位置 **204,800 → 191,488**。HIP 0 反序配對為 **6,981 → 7,218** 及 **7,009 → 7,199 有效 token/s（+3.39%／+2.70%）**，峰值保留顯存 **38.26 → 38.18 GiB**。另固定每更新 96 列，稀疏配方由 B32×3 改成 B48×2 為 **7,278 → 7,425（+2.02%）**，顯存 **41.23 → 50.43 GiB**。單張 4090 用 B8×12、相同快取和更新批量的相同 14 步窗口為 **7,590**，對照期間取樣只觀察到一個 GPU 程序。[裁切反序配對](../results/diamondhill-perf/rocm/parity-qwen-cot-v2/trim/summary.json) · [96 列同卡配對](../results/diamondhill-perf/rocm/parity-qwen-cot-v2/large/summary.json) · [96 列跨裝置配對](../results/diamondhill-perf/rocm/parity-qwen-cot-v2/large/matched-4090.json)

調整稀疏梯度的 FP32 算序，讓反向 KL 先乘上游梯度再乘機率，並在兩項稀疏梯度合併後加入密集梯度。4090 的六組合成詞表壓力測試均與 eager PyTorch 的 BF16 logits 梯度逐位元一致。兩個編譯詞表頭的合成形狀中，原版與修正版相對編譯 PyTorch 的梯度差相同，約 `8.4e-6–1.6e-5`（輸入）及 `9.1e-8–1.2e-7`（權重）。HIP 6 再用兩個原始 CoT 微批比較，修正版相對稠密基線的完整梯度 L2 差為 **0.333%／0.314%**，原稀疏版為 **0.326%／0.328%**。兩版的 loss 和路由標籤與基線相同。首次啟動時探針傳入舊版 runtime 未支援的 Writer 打包參數，目前僅在實際啟用打包時才傳入該參數。[合成壓力測試及編譯詞表頭](../results/diamondhill-perf/rocm/parity-qwen-cot-sparse-vocab/ordered-4090-head.json) · [MI250 完整梯度](../results/diamondhill-perf/rocm/parity-qwen-cot-sparse-vocab/ordered-gradients.json)

在 HIP 2 以稠密實作重複相同兩個 CoT 微批，兩次完整梯度的最大絕對差與相對 L2 差皆為 **0**。這兩個微批中，僅切換至稀疏詞表反向才會重現上述差異。[稠密重複對照](../results/diamondhill-perf/rocm/parity-qwen-cot-sparse-vocab/dense-repeat.json)

HIP 4 的實際前反向稽核確認，兩版送入詞表頭的隱狀態及 CE／KL 上游梯度逐位元一致。三個詞表塊的輸入梯度相對 L2 差為 **0.0022%–0.0067%**，綁定嵌入權重梯度差為 **0.193%／0.205%**，全模型則為 **0.333%／0.314%**。詞表頭的梯度差在進入主幹前已存在。[梯度邊界稽核](../results/diamondhill-perf/rocm/parity-qwen-cot-sparse-vocab/vocabulary-boundary.json)

從兩個真實微批各取 512 列，用同一份 BF16 logits 和實際 CE／KL 上游梯度重播。兩版 CE 和 KL 向量逐位元一致，logits 梯度相對 L2 差為 **`3.14e-6`／`1.64e-6`**，最大絕對差為 **`1.49e-8`／`7.45e-9`**。差異起於詞表損失的反傳，投影與主幹的梯度比較再將其放大。[相同 logits 的前反向重播](../results/diamondhill-perf/rocm/parity-qwen-cot-sparse-vocab/logits-boundary.json)

以 Inductor 編譯有序稀疏反向所用的逐列係數計算，對同一批 logits 重播。相對 L2 差為 **`3.20e-6`／`1.63e-6`**，和 eager 係數處於相同量級。兩個微批的最大絕對差也維持相同。[編譯與 eager 係數的配對](../results/diamondhill-perf/rocm/parity-qwen-cot-sparse-vocab/logits-compiled-coefficients.json)

在 HIP 0 啟用稀疏反向核心的浮點乘加融合，兩個微批的 logits 梯度相對 L2 差仍為 **`3.09e-6`／`1.64e-6`**，CE 和 KL 前向逐位元一致。融合旗標保留供重播。[乘加融合稽核](../results/diamondhill-perf/rocm/parity-qwen-cot-sparse-vocab/logits-fp-fusion.json)

沿用前向留下的 Top-64 機率與總機率，並按 Inductor 的順序先歸約負的稀疏貢獻再加 CE。兩份各 512 列的相同 logits 重播中，BF16 梯度位元差由 **2,370,812／4,150,180** 個降到 **945／1,377** 個，相對 L2 差降至 **`5.33e-10`／`3.62e-9`**。其中 Top-64 或金標位置只各差 **1／4** 個。在完整的 8,192／7,922 列詞表分塊重播，BF16 梯度仍差 **40,705／160,119** 個，相對 L2 差為 **`3.42e-5`／`4.31e-6`**。接入兩個真實 B32 微批後，路由標籤一致，完整模型梯度相對 L2 差為 **0.293%／0.312%**。此候選以同資料 128 步配對檢查開發集 CE 與整步速度。[512 列及完整模型](../results/diamondhill-perf/rocm/parity-qwen-cot-sparse-vocab/logits-saved-statistics.json) · [完整詞表分塊](../results/diamondhill-perf/rocm/parity-qwen-cot-sparse-vocab/logits-whole-chunk.json) · [128 步入口](../results/diamondhill-perf/rocm/parity-qwen-cot-sparse-vocab/saved-pair.sh)

HIP 0 的同卡 128 步配對各取暖機後 101 個更新，排除含定期評估的區間。兩臂都訓練相同的 **426,103 個計時監督 token**，吞吐 **6,752 → 6,974 有效 token/s（+3.29%）**，峰值保留顯存 **49.90 → 38.55 GiB**。同一份 64 條開發解答在末步的深／淺 CE 為 **1.51349 → 1.54146／1.64759 → 1.66682 nats**。[128 步結果](../results/diamondhill-perf/rocm/parity-qwen-cot-sparse-vocab/saved-pair-summary.json)

另在 HIP 6 只把 CE 的金標梯度改成逐欄遮罩，保留 Inductor 原有 KL 反向。真實 B32 的 CE、KL、路由目標及路由標籤一致，完整模型梯度相對 L2 差為 **0.180%／0.199%**。同一 HIP 0 另跑 128 步配對，為 **6,729 → 6,867 有效 token/s（+2.06%）**，峰值保留顯存 **49.90 → 42.32 GiB**。第 64、96 步的深／淺開發 CE 均略低，終點則為 **1.51349 → 1.56040／1.64759 → 1.70631 nats**。兩輪實驗的稠密對照在五個開發讀數完全相同；目前兩個候選各量一組配對，訓練入口沿用稠密反向。[微批梯度](../results/diamondhill-perf/rocm/parity-qwen-cot-sparse-vocab/masked-gold-grad.json) · [128 步結果](../results/diamondhill-perf/rocm/parity-qwen-cot-sparse-vocab/masked-gold-pair-summary.json)

在同一 CoT B32 配方保留 FLA 前向的 WY 表示與遞推中間量，兩臂均使用稠密詞表反向。HIP 0 的兩組反序配對各跑 128 步並取暖機後 101 個更新，吞吐 **6,728 → 6,864（+2.02%）** 和 **6,727 → 6,853 有效 token/s（+1.87%）**，峰值保留顯存 **49.90 → 52.15 GiB**。四臂的逐步訓練指標、64 條開發解答的五次讀數、末步完整梯度、參數與 AdamW 動量雜湊均相同。重跑入口以 `retained-fla forward` 或 `retained-fla reverse` 選擇順序。[128 步正反序結果](../results/diamondhill-perf/rocm/parity-qwen-cot-sparse-vocab/retained-fla-training.json) · [重跑入口](../results/diamondhill-perf/rocm/parity-qwen-cot-sparse-vocab/saved-pair.sh)

只保留遞推狀態及更新後的 V，反向重算 W，可將峰值保留顯存由完整保留版的 **52.15 GiB** 降至 **51.58 GiB**。同卡 128 步配對為 **6,733 → 6,832 有效 token/s（+1.48%）**，同樣取暖機後 101 步。逐步訓練、五次開發集評估和末步完整梯度、權重及 AdamW 動量皆逐位元一致。重跑入口選 `state-fla`。[訓練結果](../results/diamondhill-perf/rocm/parity-qwen-cot-sparse-vocab/retained-state-training.json) · [重跑入口](../results/diamondhill-perf/rocm/parity-qwen-cot-sparse-vocab/saved-pair.sh)

#### Writer 變長序列打包

使用現成的 Reader 列偏移，把每列有效提示與解答打包進 Writer。DeltaNet 的因果卷積和遞迴皆用列偏移重置狀態，完整注意力也使用同一組分段和逐列位置。首版將 FLA 的變長索引準備收入編譯圖，第二次更新出現非有限梯度。修正後由 FLA 在編譯圖外準備索引，保留 Writer 投影的區域編譯。對兩個真實微批修改第一列首 token，其餘 **7,538／6,953** 個鍵值位置和 **4,006／3,783** 個 Writer 查詢逐位元一致。打包相對原 Writer 的完整 BF16 梯度相對 L2 差為 **1.12%／1.17%**，路由標籤分別有 **44／4,195** 與 **42／3,961** 個改變。[列隔離及梯度](../results/diamondhill-perf/rocm/parity-qwen-cot-v2/writer/audit-retry/pack-writer-gradients.json) · [首版中止紀錄](../results/diamondhill-perf/rocm/parity-qwen-cot-v2/writer/smoke/run.log)

以下配對都沿用原版詞表反向與 4,096 位置分塊。B32 的 128 步長組先跑原版，32 步短組先跑打包。吞吐取暖機後有蒸餾監督的位置。

| 每次更新 | 同卡原版 → 打包 | 吞吐增加 | 峰值保留顯存 |
| --- | ---: | ---: | ---: |
| B32，128 步 | 6,713 → 7,782 | 15.9% | 49.90 → 43.29 GiB |
| B32，32 步 | 6,735 → 7,782 | 15.5% | 49.59 → 43.10 GiB |
| B48×2，24 步 | 7,140 → 8,331 | 16.7% | 60.84 → 52.65 GiB |

128 步配對的 Writer 計算位置少 **41.0%**，全部 64 條開發解答的深／淺 CE 分別 **1.50013 → 1.49647** 和 **1.63914 → 1.62585 nats**。32 步配對的 8 條開發解答深／淺 CE 高 **0.00790／0.00586 nats**，96 列配對各低約 **0.00052／0.00058 nats**。96 列打包配方相當於同資料原版 4090 的 **109.8%**。[128 步配對](../results/diamondhill-perf/rocm/parity-qwen-cot-v2/writer/dense-long/summary.json) · [32 步配對](../results/diamondhill-perf/rocm/parity-qwen-cot-v2/writer/dense-reverse/summary.json) · [96 列同卡配對](../results/diamondhill-perf/rocm/parity-qwen-cot-v2/writer/dense-96/summary.json) · [原版 4090 參照](../results/diamondhill-perf/rocm/parity-qwen-cot-v2/writer/dense-96/matched-4090-unpacked.json)

在另一張空閒 4090 測同一旗標，B8×12 和 4,096 分塊遇到顯存不足，B16×6 和 1,024 分塊亦同。B8×12 改為 1,024 分塊後完成，與 MI250 計時窗口同為 **178,080 個監督位置**，量得 **7,284 有效 token/s、22.49 GiB**。目前測得最快的 4090 96 列配置仍是原版的 **7,590**。[打包跨裝置對照](../results/diamondhill-perf/rocm/parity-qwen-cot-v2/writer/dense-96/matched-4090-packed.json) · [4090 執行與顯存紀錄](../results/diamondhill-perf/rocm/parity-qwen-cot-v2/4090/)

### 尚有差距的 Native Reader 算子

在 12Q／3KV、頭寬 64、微批 16、上下文 1,024 的獨立前反向基準，AOTriton 約 2.72 ms，CK 2.68 ms，將 KV 逐頭展開約 2.90 ms，將 GQA 分組搬到批次維度約 2.76 ms。FlexAttention 約 4.65 ms，將同一 KV 頭的查詢併到序列維度後，以 eager 計時約 5.02 ms，同協定下 AOTriton 為 2.75 ms。FlashAttention v2.8.3 的 Triton 路徑兩種輸入配置出現大幅反向誤差，原配置的 `dV` 相對 L2 為 1.35，連續配置的 `dQ` 相對 L2 為 0.68。日常訓練沿用 AOTriton。[GPU 6 算子測試](../results/diamondhill-perf/rocm/parity-attention-gcd6/) · [GPU 4 算子測試](../results/diamondhill-perf/rocm/parity-attention-gcd4/) · [GEMM 形狀測試](../results/diamondhill-perf/rocm/parity-native-gemm-gcd4/probe.json)

`d=192`、12 Mbit 的第 331 輪使用同一份第 330 輪權重與 AdamW 狀態。單 GCD 的固定形狀原配方為 **14.62 秒**，載入 gfx90a 的 TunableOp 表後為 **13.02 秒**，回憶均為 **7,954/8,192**。這相當於已歸檔的同配方單張 4090 吞吐 **55.9%**。逐元素 autotune 為 12.86 秒、7,937/8,192，合併 Writer QKV 為 13.10 秒、7,944/8,192，編譯交叉熵為 13.05 秒、7,949/8,192。TunableOp 表在同版本 PyTorch、HIP、rocBLAS 與 hipBLASLt 上重播時關閉線上調優。[既有 4090 基準](mi250-pytorch-kernel-profile.md) · [TunableOp 表](../results/diamondhill-perf/rocm/d192-tunable-gcd4/tuning.csv) · [窄模型整輪讀數](../results/diamondhill-perf/rocm/d192-tunable-gcd4/step.log)

目前閃速注意力使用 AOTriton。PyTorch 的 CK SDPA 探測結果是架構支援 `1`、建置支援 `0`。另在隔離目錄編譯頭寬 64 的 FlashAttention CK 擴充，沿用現有 PyTorch ABI。[FlashAttention CK 支援範圍](https://github.com/Dao-AILab/flash-attention#amd-rocm-support)

獨立 CK 擴充在 `gfx90a` 的前反向都跑通。原生固定 26 層、微批 16、區域編譯下，AOTriton 與 CK 分別為 **47.54k／47.60k tokens/s**。AOTriton 的注意力前反向合計 67.5 ms，CK 合計 67.6 ms。CK 的前向 13.2 → 9.7 ms，反向 54.3 → 57.9 ms。整步兩者相當，日常配方可沿用已裝的 AOTriton。[CK 整步與 kernel 追蹤](../results/diamondhill-perf/rocm/ck-attention-gcd4/)

窄模型另外掃了 wave64 的 BF16 MFMA `16×16` 和 `32×32` tile。手寫 GEMM 把權重轉型融入載入，但六個代表形狀的最快手寫 tile 都慢於相應的調優 BLAS 路徑。自訂 RMSNorm 則有收益。算子測試選了每 tile 8 列、2 waves、權重歸約欄寬 16，代表形狀的加權前反向從 22.09 降至 **17.32 µs**。同一訓練輪再批次做投影權重的 BF16 轉型，完整耗時到 **12.25 秒**，回憶 **7,943/8,192**。[MFMA 掃描](../results/diamondhill-perf/rocm/wave64-gcd6/probe.json) · [RMSNorm 掃描](../results/diamondhill-perf/rocm/d192-rms-tile-gcd6/tiles.json) · [完整訓練輪](../results/diamondhill-perf/rocm/d192-rms-casts-gcd6/step.log)

再將恢復後的 AdamW 擷取成單獨 HIP Graph，並核對圖重播的更新數。用新基準入口複測兩次為 **12.12、12.22 秒**，均答對 **7,943/8,192**。對應已歸檔的 4090 平均 7.285 秒，吞吐約 **59.9%**。配方由 `--wave64-rms --batch-weight-casts --graph-optimizer --tuning-table` 可重播。[第 1 次複測](../results/diamondhill-perf/rocm/d192-final-repeat-gcd6/step-1.log) · [第 2 次複測](../results/diamondhill-perf/rocm/d192-final-repeat-gcd6/step-2.log) · [Wave64 RMSNorm](../native_reader_wave64_rmsnorm.py)

### 重現原生單 GCD 配方

在 `DiamondHill:/media/PM4500/skipllm/diamondhill-perf` 以原測量環境執行。`--tuning` 讀取已存在的表，暖機後測量 48 次更新。

```bash
ROCR_VISIBLE_DEVICES=4 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
  /home/pc/anaconda3/envs/gemma4-cpu/bin/python -u code/native_reader_training_bench.py \
  --micro 16 --compile-head --compile-blocks --blas cublaslt --warm 6 --steps 48 \
  --tuning runs/native26-tunable16-gcd6/tuning.csv --out runs/native26-repeat.json
```

### AOTriton 分離式注意力反向

使用已安裝的 AOTriton 0.11.2 和 PyTorch 的同一前向，反向把 `dK/dV` 與 `dQ` 拆開執行。微批 32、上下文 1,024、12Q／3KV、頭寬 64 的前反向由 **5.12 降到 4.53 ms**，兩邊計入輸出及暫存區配置。微批 16 的兩種上游梯度布局均通過 FP32 參照，回傳的梯度相對 L2 小於 0.26%。相同資料前向與反向在 FP32 參照和實際 BF16 訓練中分別核對。[配對算子測試](../results/diamondhill-perf/rocm/parity-aotriton-split-gcd6/allocation-matched.json) · [AOTriton 0.11.2b 原始碼](https://github.com/ROCm/aotriton/blob/0.11.2b/v3src/flash/attn_bwd.cc)

固定輸入的固定 26 層，兩次預設為 59.11k／59.12k，分離式為 **60.41k tokens/s**。首次抽樣梯度與終點 loss 完全相同。相同 FineWeb 切片每步 32,768 tokens，固定 26 層 **59.40k → 60.96k（+2.6%）**，動態 36 層 **37.38k → 38.18k（+2.1%）**，各組記錄點的梯度範數、深淺路徑 CE 和路由 BCE 完全相同。[固定輸入整步與 GPU 追蹤](../results/diamondhill-perf/rocm/parity-aotriton-steps-gcd6/) · [FineWeb 同資料配對](../results/diamondhill-perf/rocm/parity-aotriton-fineweb-gcd6/)

動態 36 層的 DP2 在相同微批 8、每步 32,768 tokens、FP32 歸約下，由 63.85k 升到 **65.18k tokens/s（+2.1%）**。第 2 步完整梯度、更新前後權重和 AdamW 動量在兩個 rank 間及兩組配方間逐位元一致，所有記錄點的 loss 和梯度範數一致。[DP2 計時與數值稽核](../results/diamondhill-perf/rocm/parity-aotriton-dp2-gcd45/)

正式入口的 `--aotriton-split-library` 僅在 gfx90a 使用，符合等長 causal BF16 且頭寬 64 的呼叫走分離式反向，其餘呼叫由 PyTorch SDPA 分派。下列命令從測試環境的標頭及程式庫編譯 shim，再執行預先打包的 FineWeb 小樣本。[訓練分派](../native_reader_aotriton.py) · [shim 原始碼](../results/diamondhill-perf/aotriton_split.cc)

```bash
cd /media/PM4500/skipllm/diamondhill-perf
python_run=/home/pc/anaconda3/envs/gemma4-cpu/bin/python
torch_root=/home/pc/anaconda3/envs/gemma4-cpu/lib/python3.12/site-packages/torch
hipcc --offload-arch=gfx90a -std=c++20 -O2 -shared -fPIC \
  -I"$torch_root/include" -L"$torch_root/lib" -Wl,-rpath,"$torch_root/lib" \
  code/aotriton_split.cc -laotriton_v2 -o libsplit.so
ROCR_VISIBLE_DEVICES=6 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
  "$python_run" -m torch.distributed.run --standalone --nproc-per-node=1 code/native_reader_web_train.py \
  --data smoke-data --out runs/fineweb-split-recheck --benchmark --compile-head --compile-projections \
  --aotriton-split-library libsplit.so --tuning-table runs/native26-tuned32-gcd4/tuning.csv \
  --micro 32 --batch-rows 32 --head-chunk 16384 --steps 32 --bench-warmup 8 --memory-gib 54
```

固定 26 層每步 65,536 tokens 下，MI250 微批 32 累積兩次和微批 64 分別為 59.29k／59.40k，4090 微批 8 累積八次為 76.14k。微批 64 約 48.0 GiB。Liger 精確 CE 約省 4.5 GiB，吞吐為 48.62k，首次 loss 相同、抽樣梯度相對 L2 差 0.65%。TorchTitan 微批 32 的 Liger 讀數為 45.48k，原本為 53.61k。另測區域編譯含 GEMM autotune 為 59.14k，和已調優 BLAS 的同形狀讀數相近。[批量掃描](../results/diamondhill-perf/rocm/parity-native-widebatch-gcd4/) · [Liger 測試](../results/diamondhill-perf/rocm/parity-liger-gcd4/) · [Inductor autotune](../results/diamondhill-perf/rocm/parity-inductor-gemm-gcd4/native32.json)

18 個 Query 權重梯度的 BF16 GEMM 逐層執行為 6.24 ms。輸入已連續堆疊時批次 GEMM 為 5.36 ms，計入當步堆疊則為 10.53 ms。FFN 的成對投影也被搬運抵銷。[權重梯度形狀讀數](../results/diamondhill-perf/rocm/parity-batched-grad-gcd4/probe.json)

### Wave64 SwiGLU 與詞表形狀

原生 FFN 的 Gate/Up 已由 GEMM 一次投影。Wave64 核心每次讀取同一列的兩半，直接寫入兩個梯度區段，省去原先反向分別遮罩計算兩半的工作。FP32 算式按現有 Inductor 的 `exp`、除法與乘法順序，最後轉回 BF16。已選的配置是每區塊 2,048 個元素和 8 waves，8,192 tokens 的前反向由 **0.411 降到 0.234 ms**，32,768 tokens 由 **1.452 降到 0.913 ms**。兩組的輸出及全部輸入梯度均與 Inductor 逐位元一致，抽樣 FP32 參照誤差與原編譯版相同。[算子數值與計時](../results/diamondhill-perf/rocm/parity-fineweb-swiglu-exact-gcd5/probe.json) · [Wave64 核心](../native_reader_wave64_swiglu.py)

正式 FineWeb 入口可選 `--compile-projections --wave64-swiglu`，限定 gfx90a 的連續 BF16、Gate/Up 寬 4,096 張量。固定及動態模型的參數和 checkpoint 形狀相同。HIP 5 的 32 步配對中，兩種模型的首步完整梯度、更新前後權重與 AdamW 動量一致，各記錄點的 CE、路由 BCE 和梯度範數也一致。HIP 5 與調優程序共用一個 MI250 封裝，主吞吐採用另一次在 HIP 6 的讀數。[32 步數值稽核](../results/diamondhill-perf/rocm/parity-fineweb-swiglu-exact-gcd5/) · [訓練入口](../native_reader_web_train.py)

HIP 6 的固定 26 層為 **61.01k → 62.50k（+2.4%）**，動態 36 層兩次對照是 **38.91k／38.91k**，啟用後為 **39.93k（+2.6%）**。HIP 6、7 的動態 36 層 DP2 同一更新量為 **64.54k → 66.01k（+2.3%）**。DP2 的首步完整梯度、權重及 AdamW 動量逐位元一致，後續記錄點存在小幅差異。[同 GCD 基準](../results/diamondhill-perf/rocm/parity-fineweb-swiglu-gcd6/) · [新版完整步和 DP2](../results/diamondhill-perf/rocm/parity-fineweb-swiglu-exact-gcd6/)

TorchTitan 26 層兩組均採合併 Gate/Up、實數 RoPE、微批 32，使用同一 SwiGLU 核心後由 **53.88k 增至 55.52k（+3.1%）**。首步和終點 loss 完全一致，首步抽樣梯度逐位元相同。基準以 `--model titan --pack-ffn --compile-blocks --wave64-swiglu` 選取。[TorchTitan 配對](../results/diamondhill-perf/rocm/parity-titan-swiglu-gcd6/) · [TorchTitan 基準入口](../native_reader_training_bench.py)

直接把詞表分塊從 16,384 加至 32,768 tokens，固定 26 層為 60.75k／60.58k，動態 36 層為 38.88k／38.94k，固定組增加約 1.47 GiB 峰值配置。另按真實詞表 50,257、實體 stride 50,304 測了三個 BF16 GEMM。改全域 BLAS 偏好或將邏輯詞表補齊到 50,304，皆未改善三個 GEMM 合計。針對原布局的單項調優將投影由 **11.41 降至 10.56 ms**、輸入梯度由 **9.29 降至 9.02 ms**，兩項對抽樣 FP32 參照的相對 L2 分別約 0.166% 和 0.167%。權重梯度的搜尋到 420 秒時達到時限。[詞表分塊](../results/diamondhill-perf/rocm/parity-fineweb-head-shapes-gcd6/) · [GEMM 讀數與調優表](../results/diamondhill-perf/rocm/parity-fineweb-vocab-tuning-gcd4/)

把前兩項結果合入原表並於 HIP 4 重播，固定 26 層由 **62.37k 到 62.49k（+0.20%）**。首步抽樣梯度相對 L2 差 0.256%，終點 CE 差 0.00966 nats。主配方沿用原表。[整步基準](../results/diamondhill-perf/rocm/parity-fineweb-vocab-tuning-gcd4/fixed-standard/done.json) · [合併表回放](../results/diamondhill-perf/rocm/parity-fineweb-vocab-tuning-gcd4/fixed-tuned/) · [詞表 GEMM 探針](../results/diamondhill-perf/web_vocab_gemm_probe.py)

### 注意力輸出布局與 Gate/Up 融合

使用分離式注意力反向及 Wave64 SwiGLU，固定 26 層的第 8 步牆鐘 **523.8 ms**，GPU 核心累計 521.7 ms，其中 GEMM **309.2 ms**、注意力 **117.2 ms**。動態 36 層的相同更新量為 **818.7 ms**，GEMM 491.2 ms、注意力 176.8 ms。兩份時間線各取一個已暖機的更新。[固定 26 層](../results/diamondhill-perf/rocm/parity-web-kernel-budget-gcd6/fixed/budget.json) · [動態 36 層](../results/diamondhill-perf/rocm/parity-web-kernel-budget-gcd4/dynamic/budget.json) · [時間線分析程式](../results/diamondhill-perf/web_kernel_budget.py)

保持 Query 的原有布局，由 AOTriton 直接依序列順序寫出 attention output。輸出投影可直接使用 view。8,192 和 32,768 tokens 的算子輸出與三個輸入梯度皆與原路徑逐位元相同。FineWeb 固定及動態的 32 步配對中，首步完整梯度、權重與 AdamW 動量雜湊一致，各記錄點的 loss 和梯度範數一致。CLI 以重編後的 shim 開啟 `--aotriton-split-library libsplit.so --aotriton-sequence-output`。[算子對照](../results/diamondhill-perf/rocm/parity-attention-layout-gcd6/direct-forward.json) · [整步與數值核對](../results/diamondhill-perf/rocm/parity-attention-layout-gcd6/) · [shim 原始碼](../results/diamondhill-perf/aotriton_split.cc)

| 配方 | 峰值配置顯存，原版 → 序列優先輸出 | 吞吐，原版 → 序列優先輸出（tokens/s） |
| --- | ---: | ---: |
| 固定 26 層，微批 32 | 26.13 → 24.91 GiB | 62.35k → 62.31k |
| 動態 36 層，微批 32 | 39.69 → 37.86 GiB | 39.73k → 39.92k |
| 固定 26 層，微批 64 | 48.76 → 46.32 GiB | 62.64k → 62.07k |

固定 26 層每步 65,536 tokens，微批 32 累積兩次為 62.78k。把 Query 也改成序列優先的配對則為 62.35k → 62.05k，首步抽樣梯度相對 L2 差 0.527%。[大更新量讀數](../results/diamondhill-perf/rocm/parity-web-large-update-gcd4/) · [Query 改布局的稽核](../results/diamondhill-perf/rocm/parity-attention-layout-gcd6/sequence-major-query/audit.json)

融合 Gate/Up GEMM 與 SwiGLU，在微批 8 的單項前向由 0.605 降至 0.536 ms，微批 32 由 2.076 增至 2.109 ms。微批 8 的 DP2 完整訓練步由 65.57k 至 65.71k，首步抽樣梯度相對 L2 差 0.415%，第 32 步的深路徑 CE 差 0.108 nats。主訓練配方沿用分離 GEMM 與 SwiGLU。[配對量測](../results/diamondhill-perf/rocm/parity-gate-epilogue-gcd4/) · [GEMM 融合探針](../results/diamondhill-perf/gate_epilogue_probe.py)

### 跨層編譯、GQA 反向與 GEMM 預算

相鄰層以 2 或 3 層一組交給 Inductor，維持同樣的資料、微批 32、每次更新 32,768 tokens 和模型數學。各跑 24 步、取後 18 步。固定 26 層單層編譯兩次為 **61.80k／61.86k**，兩層和三層一組分別為 **62.35k／62.46k**。動態 36 層單層與三層一組分別為 **40.27k／40.04k**。首步抽樣梯度相對 L2 差在 0.45%–0.50%，24 步內深路徑 CE 最大差為固定 0.0024 nats、動態 0.0142 nats。[整步配對和狀態稽核](../results/diamondhill-perf/rocm/parity-web-region-groups-gcd6/) · [群組編譯探針](../results/diamondhill-perf/projection_groups_probe.py)

在微批 32、12Q/3KV、上下文 1,024 的注意力反向，複製 KV 使得兩個或一個 Query 共享一份 KV 時，即使 KV 已排好也是 3.79／3.91 ms，計入複製為 3.94／4.22 ms。原分離式反向為 3.60 ms。以 Triton 直接打包共用 KV 的四個查詢頭，反向為 4.24 ms。再讓 dQ 共用分數計算並以 FP32 atomic 加總，反向為 9.56 ms，三項梯度對 FP32 參照的相對 L2 差皆低於 0.26%。[KV 複製對照](../results/diamondhill-perf/rocm/parity-gqa-backward-groups-gcd4/probe.json) · [打包與融合計時](../results/diamondhill-perf/rocm/parity-packed-gqa-backward-gcd2/) · [Triton 探針](../results/diamondhill-perf/packed_gqa_backward_probe.py)

微批 32 的四個 FFN 反向 GEMM，原調優表合計 **4.743 ms**，給 hipBLASLt 256 MiB 工作區重新搜尋後為 **4.762 ms**。Gate/Up 權重梯度小幅下降，其餘讀數抵銷收益。每個候選都和同一批 BF16 輸入轉成 FP32 後算出的抽樣矩陣值核對。[GEMM 配對](../results/diamondhill-perf/rocm/parity-ffn32-workspace-gcd4/)

固定 26 層按每個稠密線性權重每 token 的前向與兩個反向 GEMM 計，共約 **38.84 TFLOP／更新**。配合 309.2 ms 的 GEMM 時間，等效約 125.6 TFLOPS。按 MI250 雙 GCD 的官方 BF16 峰值 362.1 TFLOPS 折算，單 GCD 以峰值執行這些 GEMM 約需 214.5 ms。把其餘時間固定在實測的 214.6 ms，理想整步約 429.1 ms，已接近 4090 的 428.8 ms。這是依賴理想峰值與固定其餘時間的估算，可用來判斷只調 GEMM 的空間。[固定組實際時間線](../results/diamondhill-perf/rocm/parity-web-kernel-budget-gcd6/fixed/budget.json) · [4090 配對](../results/diamondhill-perf/4090-fineweb/static8-32k-regions/done.json) · [AMD MI250 規格](https://www.amd.com/en/products/accelerators/instinct/mi200/mi250.html)

### 權重布局與混合注意力核心

微批 32 用相同 BF16 權重值，將每個投影權重切換為欄連續布局，分別量 forward、輸入梯度和權重梯度。按固定 26 層各形狀呼叫數加權，現有行連續調優表為 **251.07 ms**，欄連續配預設 BLAS／hipBLASLt 為 **261.30／261.43 ms**。這是投影 GEMM 微基準，排除了詞表及其餘訓練算子。各方向對抽樣 FP32 參照的相對 L2 差低於 0.18%。[權重布局計時](../results/diamondhill-perf/rocm/parity-projection-weight-layout-gcd6/probe.json) · [探針程式](../results/diamondhill-perf/projection_layout_probe.py)

將 GQA 的四個共享 KV 查詢頭分別算 dK/dV，在 FP32 暫存區加總，並把因果遮罩限於對角區塊。微批 32／8 的完整注意力反向為 **4.82／1.35 ms**，現成 AOTriton 是 **3.56／1.09 ms**。dQ、dK、dV 相對 FP32 的 L2 差低於 0.25%。[逐查詢頭反向對照](../results/diamondhill-perf/rocm/parity-split-head-gqa-gcd2/probe.json) · [探針程式](../results/diamondhill-perf/split_head_gqa_probe.py)

另以 FlashAttention 2.8.3 的 CK 前向搭配原 AOTriton 分離式反向。CK 直接把輸出寫進序列優先布局，與原路徑的 stride 相同。微批 32 的注意力前反向由 **4.64 降到 4.39 ms**，微批 8 由 **1.42 降到 1.32 ms**。兩種前向的 LSE 最大差 `2.38e-6`，CK 前向及混合反向對 FP32 的最大相對 L2 差為 0.251%。[混合核心微基準](../results/diamondhill-perf/rocm/parity-hybrid-ck-aotriton-gcd4/sequence-major.json) · [FlashAttention 2.8.3](https://github.com/Dao-AILab/flash-attention/tree/v2.8.3)

固定 26 層用同一份 FineWeb、微批 32、每步 32,768 tokens，按原版、混合、混合、原版依序跑，每組 32 步取後 24 步。原版兩次 **62.34k／61.68k**，混合兩次 **62.77k／63.26k tokens/s**，平均快 **1.62%**。混合組兩次軌跡一致，第一步 CE 差 `6.29e-5`。第 2 步抽樣梯度相對 L2 差 2.19%，終點訓練 CE 由 **7.6175 升到 7.7115**。這是 32 步訓練切片，沒有長程品質讀數。[固定組速度與曲線](../results/diamondhill-perf/rocm/parity-hybrid-ck-aotriton-gcd4/) · [混合核心探針](../results/diamondhill-perf/hybrid_flash_probe.py)

動態 36 層以同樣步數和微批設定交錯複測，從第一步啟用雙路。原版為 **40.01k／40.05k**，混合為 **40.43k／40.46k tokens/s**，平均快 **1.05%**。第 2 步抽樣梯度相對 L2 差 1.33%，兩組終點的深／淺路徑 CE 分別為 **7.6884／7.6619** 與 **7.6786／7.6835**。初版排程誤用了純深暖身，讀數已排除。兩種模型的混合核心都保留為實驗選項，正式入口仍採 AOTriton 前向與分離式反向。[雙路速度與曲線](../results/diamondhill-perf/rocm/parity-hybrid-ck-aotriton-dual-gcd6/)

### GEMM 與詞表交叉熵的切塊對照

32768 列的 query/out、KV、gate/up 和 down 投影各量前向、輸入梯度與權重梯度。前兩類運算用 16,384、8,192 或 4,096 列直接寫入輸出切片。權重梯度用同樣的切法產出 FP32 部分和，最後轉為 BF16。12 種測量皆以已調優的整塊 GEMM 最快。例如 gate/up 權重梯度 **1.56 ms**，最快切塊仍要 **8.51 ms**。各候選抽樣 L2 誤差皆低於 0.18%。[GEMM 讀數](../results/diamondhill-perf/rocm/parity-split-projections-gcd6/probe.json) · [探針程式](../results/diamondhill-perf/split_projection_probe.py)

用 50,257 詞、BF16 logits 與相同物理列步幅量全量交叉熵。16,384 列的原 Inductor 前反向是 **8.30 ms**，分塊計算並合併正規化統計最快為 **12.89 ms**，整列計算統計並分塊輸出梯度最快為 **14.16 ms**。8,192 列三組分別為 **4.17／6.46／7.05 ms**。最大 loss 差 `1.91e-6`，抽樣梯度相對 L2 差低於 `2.1e-6`，忽略列梯度為零。以上只計交叉熵，詞表投影 GEMM 另計。兩類切塊均保留作為算子對照。[交叉熵讀數](../results/diamondhill-perf/rocm/parity-vocab-ce-tiles-gcd4/) · [探針程式](../results/diamondhill-perf/vocab_ce_tiles_probe.py)

### 固定路由分組的動態訓練

`--router-group-rows 8` 讓實體微批可從 8 增到 32 列，同時在每 8 列內各自依正向 CE 收益選前 30%。兩種微批配置的資料順序、損失權重和總更新量相同。此選項以 token 順序處理同分，並把組大小寫進 checkpoint 的相容性設定。未指定選項時使用整個微批的 Top-k。實驗在 gfx90a 上用連續值、含同分與全零的 36 組測例，比對逐組、合批以及 CPU 參考的遮罩，全部逐位元相同。[訓練入口](../native_reader_web_train.py) · [遮罩稽核](../results/diamondhill-perf/rocm/parity-router-group-grain-gcd6/target-check.json)

動態 36 層從第 1 步啟用雙路。單 GCD 的兩種微批配置交錯執行，兩者均使用 `--router-group-rows 8`。微批 8 的兩次讀數為 **34.67k／34.68k**，微批 32 為 **39.96k／40.02k tokens/s**，平均快 **15.3%**。各自使用該形狀的 TunableOp 表，詞表分塊分別為 8192、16384。峰值分配顯存為 **14.00、37.86 GiB**。RTX 4090 的微批 8、相同路由分組，為 **48.31k tokens/s**，單 GCD 大微批達其 **82.8%**。[MI250 記錄](../results/diamondhill-perf/rocm/parity-router-group-grain-gcd6/) · [4090 記錄](../results/diamondhill-perf/4090-fineweb/router-grain8-stable/)

兩平台使用同一份打包資料，首次更新前的完整權重雜湊相同。以 MI250 微批 8 為參照，MI250 微批 32 和 4090 的首步抽樣梯度相對 L2 差為 **0.34%／0.40%**。MI250 兩種微批各自兩次的首步梯度、權重和 AdamW 動量均逐位元一致。第 32 步時，MI250 微批 32 的深、淺訓練 CE 比微批 8 高 **0.0108、0.0094 nats**。這組測量驗證了相同路由分組的短程吞吐，長程訓練品質另需實測。[配對結果與精度稽核](../results/diamondhill-perf/paired-throughput.json)

### 大微批與詞表梯度的顯存開銷

比較微批 32／48／64 時，路由仍每 8 列一組，每次更新固定 192 列，即 **196,608 tokens**。用相同 FineWeb 片段的重播資料，兩平台的打包資料 SHA-256 和 CPU 初始權重雜湊一致。每組 8 步取末 6 步。常規路徑在微批 64 的詞表投影達 60 GiB 配額而中止。[各組執行紀錄](../results/diamondhill-perf/rocm/parity-large-micro-router-grain/) · [4090 配對](../results/diamondhill-perf/4090-fineweb/large-router-grain/)

用現有編譯詞表 CE 對各塊依序計算 loss 和梯度，每塊算完即釋放 logits。微批 32 的逐路版本在同 GCD 由 **38.84 降至 34.59 GiB**，整步由 **40.69k 至 40.65k tokens/s**。首步抽樣梯度與 8 步的深淺 CE、路由 BCE 和梯度範數一致。另將兩路詞表權重梯度依原反向加總順序寫入同一個 FP32 累積緩衝區，配置峰值為 **34.45 GiB**，吞吐 **40.49k tokens/s**，該次在另一顆 GCD 測得。此版本的首步完整梯度、更新前後權重、AdamW 動量雜湊及 8 步記錄點均與基準逐位元一致。[詞表串流探針](../results/diamondhill-perf/streamed_vocab_probe.py)

在微批 64，逐塊詞表反向配分塊 4096、可擴充的配置區和 61.5 GiB 配額，完成 8 步並達 **38.68k tokens/s／60.42 GiB**。分塊 8192 加上移除單 rank DDP，為 **39.17k tokens/s／59.85 GiB**。另單獨移除微批 32 的 DDP，吞吐 **40.55k**，末步深淺 CE 均升約 0.217 nats，故維持原訓練路徑。這些顯存候選的比較各用表列的配置與分塊大小。[單 rank DDP 與 64 列對照](../results/diamondhill-perf/rocm/parity-large-micro-router-grain/)

同一顆 GCD 上，微批 32 的兩輪為 **40.69k／40.79k**。微批 48 沿用舊調優表為 **39.83k**，補調 query/out、KV、gate/up 和 down 的 12 個前反向 GEMM 形狀後為 **41.45k tokens/s**。首輪限時完成 8 個形狀，續跑完成其餘 4 個。完整表使微批 48 提速 **4.1%**，比微批 32 兩輪均值快 **1.7%**，達同批量 RTX 4090 的 **84.6%**。微批 48 的首步抽樣梯度相對微批 32 的 L2 差為 **0.21%**，末步深淺 CE 均高約 **0.33 nats**。短程讀數支持保留微批 48 作為吞吐候選，常規配方沿用微批 32。[GEMM 搜尋](../results/diamondhill-perf/rocm/parity-large-micro-router-grain/b48-tuning-complete/) · [整步與數值稽核](../results/diamondhill-perf/rocm/parity-large-micro-router-grain/b48-tuned12-gcd6/) · [PyTorch TunableOp](https://docs.pytorch.org/docs/stable/cuda.tunable.html)

微批 48 在另一顆 GCD 套用同一調優表及合併詞表梯度版本，達 **41.32k tokens/s**，配置峰值由原版 **55.51** 到 **47.99 GiB**。同樣核對首步的完整梯度、更新前後權重與 AdamW 動量，以及 8 步的訓練記錄，全部與相同微批、相同調優表的基準一致。[合併詞表版本](../results/diamondhill-perf/rocm/parity-large-micro-router-grain/b48-tuned12-joint-gcd4/)

### 512 列更新與留出集驗證

訓練入口在每個 rank 的尾端允許較小的微批，依實際列數縮放 loss，最後一個微批才同步 DDP。例如單 GCD 的 `--batch-rows 512 --micro 48 --router-group-rows 8` 使用十個 48 列微批和一個 32 列尾批。路由分組由每個 rank 的列數驗證。DP2 另以每個 rank 的 `16+16` 對照 `24+8`，兩種配置都完成 8 步，第 1 步的完整更新狀態在各自兩個 rank 間逐位元一致。[訓練入口](../native_reader_web_train.py) · [DP2 記錄](../results/diamondhill-perf/rocm/parity-tail-micro-16m/)

品質對照使用第一段 **16,777,216 個不重播的 FineWeb 訓練 token**，每次更新 524,288 tokens，前 8 步暖身，第 29 步起退火。留出集為同一份 512 列，使用 `--benchmark-eval` 每 8 步評一次。兩個 MI250 配方及 4090 從同一份 CPU 初始化權重出發，路由維持每 8 列獨立排序。GPU 計時排除留出集評估和前 8 個更新。資料來源的分割與 tokenizer 由原打包檔繼承，重播僅供較短的詞表 GEMM 回放。[配對紀錄](../results/diamondhill-perf/rocm/parity-tail-micro-16m/) · [4090 記錄](../results/diamondhill-perf/4090-fineweb/tail-micro-16m/)

| 配置 | 24 個計時更新的吞吐 | 峰值分配顯存 | 第 32 步深／淺 BPB |
| --- | ---: | ---: | ---: |
| MI250 單 GCD，32 列，GCD 6 | 40.87k tokens/s | 38.84 GiB | 2.36249／2.36507 |
| MI250 單 GCD，48+32 列，合併詞表梯度，GCD 4 | 41.34k tokens/s | 47.99 GiB | 2.36179／2.36617 |
| RTX 4090，8 列 | 48.83k tokens/s | 14.32 GiB | 2.34518／2.34435 |

兩個 MI250 配方在第 8、16、24、32 步的深淺 BPB 最大差 **0.00111**，48+32 列的吞吐為 4090 的 **84.7%**。相較前次八步測試，這次同時換成不重播的資料、較大的全域批量和較長的暖身。本輪各配方各一個種子，並行時使用不同 MI250 封裝。原始紀錄另保留零閾值的走深率，品質主表使用固定深淺路徑的 BPB。

在同一顆 GCD 0 另取 6 步中的後 4 步計時，每步同為 524,288 tokens。32 列為 **40.67k**，48+32 列合併詞表梯度為 **41.41k tokens/s（+1.81%）**。DP2 的短程驗證在同全域更新下，`16+16`／`24+8` 量得 **70.01k／69.74k tokens/s**。兩個配置的首步抽樣梯度相對 L2 差 0.273%，8 步訓練深淺 CE 最大差低於 `7.3e-4`。[同 GCD 與 DP2 對照](../results/diamondhill-perf/rocm/parity-tail-micro-16m/)

單 GCD 的投影反向亦單測 `dX`、`dW` 同 stream 或各自走一條 stream。32,768／49,152 列下，八種純 GEMM 配對走兩條 stream 都較慢，兩項梯度皆逐位元一致。另加一個殘差加法時，部分形狀有 2%–3% 的局部收益。此測試僅包含兩個 GEMM 和依賴所需的同步，資料保留作為並行排程的邊界讀數。[雙 stream 微基準](../results/diamondhill-perf/rocm/parity-projection-backward-overlap-gcd2/probe.json) · [HIP 串流語義](https://rocm.docs.amd.com/projects/HIP/en/latest/how-to/hip_runtime_api/asynchronous.html)

詞表 GEMM 使用 hipBLASLt 的啟發式清單，對 8192／16384 列的前向、輸入梯度與權重梯度各試至多 64 個演算法。保留實測改善至少 1.5% 的六個形狀，抽樣與 FP32 的相對 L2 差皆低於 0.168%。8192 列輸入梯度的候選由 **5.94 降到 4.57 ms**。用相同 GCD、微批 48、詞表分塊 8192、每次更新 196,608 tokens 回放，整步由 **40.87k 升至 41.51k tokens/s（+1.58%）**。首步抽樣梯度相對 L2 差 **0.106%**，8 步記錄點的深淺 CE 最大差約 **0.056 nats**。[掃描與調優表](../results/diamondhill-perf/rocm/parity-vocab-lt-scan-gcd2/) · [整步回放](../results/diamondhill-perf/rocm/parity-tail-micro-16m/) · [hipBLASLt 演算法 API](https://rocm.docs.amd.com/projects/hipBLASLt/en/develop/reference/ext-reference.html)

在 512 列更新上，詞表分塊 8192 配新表的 6 步短測為 **41.41k tokens/s／47.21 GiB**。32 步留出集讀數採用詞表分塊 16384 的配方。[512 列詞表回放](../results/diamondhill-perf/rocm/parity-tail-micro-16m/b48-vocab8k-speed-gcd4/)

## RCCL 歸約

GCD 6、7 上將 `HSA_NO_SCRATCH_RECLAIM=1` 限定在各自的測試程序。BF16 all-reduce 各配方測兩次，1 MiB 從約 361 降到 **64 µs**，25 MiB 從 604 降到 **269 µs**，384 MiB 從 3.42 降到 **3.05 ms**。這組數字是同步歸約，每次都核對了輸出。[RCCL 讀數](../results/diamondhill-perf/rocm/rccl-gcd67/) · [ROCm 已知問題](https://rocm.docs.amd.com/en/latest/release/changelog.html)

相同開關在 FineWeb DP2 的整步均值為 **73.14k／72.97k tokens/s**，Qwen DP4 編譯組為 **19.57k／19.52k**。這兩個實際訓練負載的差異都小於重測波動。[FineWeb DP2](../results/diamondhill-perf/rocm/web-dp2-scratch-gcd67-v2/) · [Qwen DP4](../results/diamondhill-perf/rocm/qwen-dp4-gcd4567/)

### 四 GCD 的 peer-read 與強擴展

RCCL 2.30.4 在 HIP 4–7 的預設傳輸是 `P2P/IPC`。以 `NCCL_P2P_READ_ENABLE=1` 重啟各 rank 後，日誌明確記為 `P2P/IPC/read`，再啟用 `NCCL_CUMEM_ENABLE=1` 則記為 `P2P/CUMEM…/read`。三種配置都用 rank 編碼的非均勻 BF16 整數做三次逐元素檢查，另用隨機 BF16 輸入比對 FP32 和。25 MiB 的隨機輸入相對 L2 誤差都約 0.268%。下表為 40 次平均後取最慢 rank。[歸約原始記錄](../results/diamondhill-perf/rocm/parity-collectives-dp4/) · [RCCL 診斷](https://rocm.docs.amd.com/projects/rccl/en/develop/how-to/using-rccl-diagnostics.html)

| BF16 payload | 預設 | IPC peer-read | VMM peer-read |
| --- | ---: | ---: | ---: |
| 1 MiB | 97 µs | 96 µs | 97 µs |
| 25 MiB | 534 µs | 555 µs | 556 µs |
| 128 MiB | 2.43 ms | 2.48 ms | 2.49 ms |
| 384 MiB | 7.05 ms | 7.43 ms | 7.29 ms |

實際 FineWeb 動態 36 層固定每步 65,536 tokens、微批 8，DP1／DP2／DP4 分別累積 8／4／2 次梯度。每組取暖機後相同的 12 次更新。FP32 歸約、預設 bucket 與傳輸下，DP1 為 **31.01k**，DP2 為 **60.82k**（98.1% 線性效率），DP4 兩次 **114.71k／118.25k**（平均 116.48k，93.9%）。[強擴展與完整訓練記錄](../results/diamondhill-perf/rocm/parity-fineweb-ddp/)

| DP4 歸約設定 | tokens/s | 第 2 步相對預設的抽樣梯度 L2 |
| --- | ---: | ---: |
| FP32，預設 bucket，IPC read | 117.83k | 0 |
| FP32，4 MiB | 112.98k | 0.0114% |
| FP32，64 MiB | 116.73k | 0.0104% |
| BF16，預設 bucket | 115.83k | 0.493% |
| BF16，64 MiB | 118.92k | 0.446% |

各組同一輪內四個 rank 的完整梯度、更新前後權重和 AdamW 一、二階動量雜湊一致。IPC read 與 FP32 預設的四項雜湊也逐位元一致，117.83k 落在兩次預設重測的範圍內。BF16 壓縮與較大 bucket 的收益最多高於最快預設約 0.6%，並改變了數值路徑。預設 FP32 仍是這個負載的實測基準。[DDP 驗證入口](../results/diamondhill-perf/ddp_probe.py) · [peer-read 更新](../results/diamondhill-perf/rocm/parity-fineweb-ddp/dp4-read/audit.json)

改用 `--compile-projections` 並維持每步 65,536 tokens、微批 8，在相同四顆 GCD 上用 16 步再比較一次。標準反向為 **125.70k**，分離式反向兩次分別為 **126.33k／126.21k**，分離式加 IPC peer read 為 **126.70k tokens/s**。peer read 比相同反向的預設傳輸均值快 0.34%，樣本僅一輪 12 個計時步。四組的每個記錄點 loss 和梯度範數一致，第 2 步完整梯度、權重及 AdamW 動量也在組間和 rank 間逐位元一致。整體保留 RCCL 的預設 FP32 傳輸。[新版 DP4 對照](../results/diamondhill-perf/rocm/parity-aotriton-dp4-gcd4567/)

同樣的分離式反向及預設傳輸在 DP1 為 33.96k，DP2 為 66.39k（97.7% 線性效率），DP4 為 126.27k（93.0%）。三種規模都維持相同的更新資料量和路由目標分組。[新版強擴展](../results/diamondhill-perf/rocm/parity-aotriton-dp4-gcd4567/)

另測 PyTorch 對稱記憶體 one-shot、two-shot 和 NCCL allocator。預設 allocator 在 1 MiB 的對稱映射階段報 OOM，NCCL allocator 的測試逾時。這三條路徑沒有形成可比讀數。[對稱記憶體測試記錄](../results/diamondhill-perf/rocm/parity-symmetric-dp4/) · [RCCL 對稱記憶體前置條件](https://rocm.docs.amd.com/projects/rccl/en/docs-7.14.1/how-to/rccl-usage-tips.html)

### 梯度歸約與反向重疊

在相同 DP4 形狀追蹤第 8 步，每步約 514 ms。梯度裁切前的 RCCL 核心共佔各 rank 29.1–57.8 ms，其中 **88.2%–91.7%** 的核心時間與反向計算重疊。以第二個微批最後一個非通訊反向核心為起點，直到最後一個歸約完成仍有 **3.9–5.5 ms**，進入梯度裁切前為 **4.1–5.7 ms**。比值以同一裝置上核心執行區間的交集計算。跨 rank 的差距含同步等待。PyTorch profiler 首輪卡在 ROCm 事件攔截，以上讀數由 rocprofv3 重跑取得。[四 rank 時間線](../results/diamondhill-perf/rocm/parity-ddp-overlap-gcd4567/rocprof/overlap.json) · [壓縮原始追蹤](../results/diamondhill-perf/rocm/parity-ddp-overlap-gcd4567/rocprof/trace-csv.tar.gz) · [分析程式](../results/diamondhill-perf/ddp_overlap_trace.py) · [rocprofv3](https://rocm.docs.amd.com/projects/rocprofiler-sdk/en/latest/how-to/using-rocprofv3.html)

四 GCD 的獨立 FP32 測試中，25 MiB 的 all-reduce、reduce-scatter＋all-gather 和 broadcast 分別為 **0.89／1.28／0.76 ms**。128 MiB 為 **2.79／3.45／1.95 ms**。前兩種歸約都通過整數逐元素驗算，隨機輸入的相對 L2 差低於 `5e-8`。broadcast 使用單一來源，量測的是複製耗時。[集合通訊讀數](../results/diamondhill-perf/rocm/parity-ddp-overlap-gcd4567/) · [集合通訊語義](https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/usage/collectives.html)

| DP4 配置 | 穩態訓練步 tokens/s | 第 2 步抽樣梯度相對 L2 |
| --- | ---: | ---: |
| 預設，同輪複測 | 125.27k | 0 |
| 梯度批次搬入 bucket | 124.63k | 0 |
| 交錯 bucket 容量，8／24／48／48／48／48／16 MiB | 123.79k | 0.0364% |
| 從第一步雙路訓練，略過未用參數檢查 | 127.65k／127.57k | 0.0311% |

前兩組的完整梯度、更新前後權重和 AdamW 動量雜湊一致。後兩組的四個 rank 組內一致，組間變更了浮點歸約。略過未用參數檢查的重測，在相同未設暫停檔的配置下為 127.57k／128.13k，保留原本設定以支援純深路徑暖身。[整步和狀態稽核](../results/diamondhill-perf/rocm/parity-ddp-overlap-gcd4567/) · [PyTorch DDP 選項](https://docs.pytorch.org/docs/2.15/generated/torch.nn.parallel.DistributedDataParallel.html)

訓練入口現在只在已指定 `--pause-file` 時才每步廣播暫停旗標。未指定時省約 **1.1 ms／步**的迴圈開銷，約 0.2% 步時。用了相同資料和初始化，三組把深淺 CE、路由 BCE、梯度範數及第 2 步的完整更新狀態核對到逐位元一致。基準另提供包含迴圈控制和記錄的 `steady_wall_tps`。[暫停旗標對照](../results/diamondhill-perf/rocm/parity-ddp-overlap-gcd4567/) · [訓練入口](../native_reader_web_train.py)

縮減通道後，RCCL 日誌確認預設 16 條及上限 8、4 條均生效。含迴圈開銷的 DP4 吞吐為 **125.15–128.04k／127.83k／127.32k tokens/s**。8 和 4 條的讀數都落在預設複測範圍內。所有 rank 在各自設定內的完整更新狀態一致。相對 16 條，8 和 4 條的抽樣梯度相對 L2 差約 0.031% 和 0.032%。[通道限制讀數](../results/diamondhill-perf/rocm/parity-ddp-overlap-gcd4567/) · [RCCL 通道設定](https://rocm.docs.amd.com/projects/rccl/en/docs-7.14.1/how-to/rccl-usage-tips.html)

### 四封裝、八 GCD 強擴展

FineWeb 動態 36 層啟用編譯投影、編譯詞表、AOTriton sequence-major 和 Wave64 SwiGLU。DP1／DP4／DP8 均使用同一份 1,024 列資料，每個微批 8 列、每步 65,536 tokens，分別累積 8／2／1 次。預設 FP32 歸約在四步暖機後量 12 步。單 GCD 為 **35.00k tokens/s**，DP4 為 **127.96k（91.4% 線性效率）**，DP8 為 **239.91k／220.72k（85.7%／78.8%）**。HIP 0–7 對應四個相鄰 GCD 對，BDF 依序是 `32/35`、`11/14`、`ae/b3`、`8e/93`。[擴展讀數與分 rank 狀態稽核](../results/diamondhill-perf/rocm/parity-web-dp8-scaling/)

DP8 追蹤第 8 步，約 272.4–272.8 ms。梯度歸約核心在各 rank 共佔 31.1–71.6 ms，**90.7%–92.6%** 與反向計算重疊。最後一個反向計算核心結束後，歸約仍需 **3.25–6.77 ms**，約單步的 1.2%–2.5%。這段尾延遲可量；已重疊區間的核心互相爭用多少，單靠區間交集無法得知。[八 rank 時間線](../results/diamondhill-perf/rocm/parity-web-dp8-collective/rocprof/overlap.json) · [壓縮原始追蹤](../results/diamondhill-perf/rocm/parity-web-dp8-collective/rocprof/trace-csv.tar.gz)

手動分層歸約在封裝內先做 reduce-scatter，由兩組跨封裝 rank 各自對半份梯度 all-reduce，再於封裝內 all-gather。每個 rank 仍取得完整 FP32 平均梯度。三個 RCCL 階段在獨立 GPU stream 排程，遵循跨通訊群組的依賴順序。獨立微基準中，25 MiB 的預設 all-reduce 和手動分層為 **0.95／1.71 ms**，128 MiB 為 **2.38／4.03 ms**。包括 257 個元素的奇數邊界在內，rank 編碼整數平均逐元素正確，隨機 FP32 輸入相對 L2 差低於 `9e-8`。[獨立集合通訊](../results/diamondhill-perf/rocm/parity-web-dp8-collective/collectives.json) · [分層歸約探針](../results/diamondhill-perf/topology_reduce_probe.py) · [PyTorch 通訊群組順序](https://docs.pytorch.org/docs/2.15/distributed.html#torch.distributed.new_group)

下表固定 DP8、每步 65,536 tokens，六步暖機後量 32 步。1,024 列 FineWeb 片段依序重複，讓所有配置用同一資料流完成 38 步。預設首尾各量一輪。各配置在八個 rank 上的第 2 步完整梯度、權重及 AdamW 動量均逐位元一致。

| DP8 配置 | tokens/s | 較預設均值 | 第 2 步抽樣梯度相對 L2 差 |
| --- | ---: | ---: | ---: |
| 預設 FP32 | 227.81k／228.24k | — | 0 |
| 手動分層 | 217.06k | −4.81% | 0.0401% |
| 8 MiB bucket | 218.72k | −4.08% | 0.0280% |
| IPC peer read | 224.96k | −1.34% | 0 |
| 強制 RCCL Tree | 227.34k | −0.30% | 0.0217% |

IPC peer read 的 RCCL 日誌確認八 rank 使用 `P2P/IPC/read`，第 2 步完整更新狀態也與預設逐位元一致。其餘變體改變了加總順序。保留預設 FP32 all-reduce 與 bucket，分層實作留作可重跑的探針。[整步基準、RCCL 日誌及狀態稽核](../results/diamondhill-perf/rocm/parity-web-dp8-collective-fixture/)

另用 DDP hook 等最後一個 bucket 就緒才開始同樣的 FP32 all-reduce。延後歸約兩次為 **217.62k／218.31k tokens/s**，同輪正常重疊為 **230.57k tokens/s**，每步省 **16.0–16.9 ms**，即平均吞吐高 **5.8%**。第 2 步完整梯度、更新前後權重和 AdamW 動量逐位元一致。所有記錄步的深淺 CE、路由 BCE 與梯度範數也完全相同。時間線的 3.25–6.77 ms 是現有重疊之後還露出的尾巴。[重疊開關對照](../results/diamondhill-perf/rocm/parity-web-dp8-deferred/) · [DDP 探針](../results/diamondhill-perf/ddp_probe.py)

以 `web250m` 的 **524,288 tokens／步**再量一次。微批仍為 8 列，DP1／DP4／DP8 各累積 64／16／8 次，最後一個微批才同步。重複同一份 1,024 列資料四次，兩步暖機後量六步。

| 規模 | tokens/s | 線性效率 |
| --- | ---: | ---: |
| DP1 | 35.33k | 100% |
| DP4 | 134.96k | 95.5% |
| DP8 | 260.74k | 92.3% |

DP8 是同批量 DP4 的 **1.93×**。各規模的第 2 步更新狀態在該組所有 rank 一致。DP4／DP8 的抽樣梯度相對單 GCD 的 L2 差為 **0.0166%／0.0174%**。這組檢查適用於相同全域批量的擴展；將小批量訓練改成此批量會一併改變更新頻率。[等批量擴展與狀態稽核](../results/diamondhill-perf/rocm/parity-web-dp8-accumulation/)

### 完整批量下的分片更新與回收重疊

用八個空閒 GCD、每步 524,288 tokens、每 GCD 微批 16 列、四次梯度累積，重測動態 36 層。各組都用相同的 1,048 萬個 FineWeb tokens、CPU 初始化、BF16 計算和 FP32 梯度歸約，路由目標維持每八列一組。五步暖機後取其餘 15 步的含迴圈吞吐。[訓練記錄及重跑命令](../results/diamondhill-perf/rocm/parity-communication-schedule-512/)

| 排程 | tokens/s | 峰值配置顯存／GCD |
| --- | ---: | ---: |
| 預設 DDP all-reduce，兩次複測 | 280,156／278,383 | 22.21 GiB |
| 高優先級 RCCL stream | 278,359 | 22.21 GiB |
| reduce-scatter、分片 AdamW、整組更新後 all-gather | 274,008 | 21.72 GiB |
| reduce-scatter、分片 AdamW 與權重 all-gather 重疊 | 280,261 | 21.72 GiB |

在同一進程以 ABBA 順序切換兩種分片排程，共量 20 步。先更新所有分片的平均步時為 **1,876.76 ms**，重疊更新及回收為 **1,869.35 ms**，平均節省 **7.41 ms**（吞吐約 **+0.40%**）。五組四步配對的中位數是 **3.13 ms**。[同進程交錯記錄](../results/diamondhill-perf/rocm/parity-communication-schedule-512/sharded-abba/curve.jsonl)

第 8 步的預設時間線約 1.85 秒。各 rank 的本地梯度完成時間相差 **24.80 ms**，個別 rank 看見的歸約尾端為 **2.22–27.02 ms**。以最後一個 rank 完成梯度為起點，整組梯度通訊的尾端是 **2.22 ms**，佔單步 **0.12%**。分片把尾端縮為 **1.18 ms**。約 **13.2 ms** 的權重回收中有 **4.1–4.4 ms** 和 AdamW 核心重疊，optimizer 的 GPU 時段仍從 **8.64–9.45 ms** 增到 **14.50–14.54 ms**。這是各配置一個更新的時間線。整步吞吐另以前表的非追蹤執行量測。[預設時間線](../results/diamondhill-perf/rocm/parity-communication-schedule-512/trace-control/overlap.json) · [分片時間線](../results/diamondhill-perf/rocm/parity-communication-schedule-512/trace-sharded/overlap.json) · [時間線分析](../results/diamondhill-perf/ddp_overlap_trace.py)

分片梯度先做同一個全域範數裁切。各配置在八個 rank 的完整梯度、更新前後權重和 AdamW 動量一致。兩種分片排程之間亦逐位元一致。高優先級 stream 和兩輪預設的完整第 2 步稽核與所有記錄點一致。分片改變了 FP32 加總順序，第 2 步抽樣梯度相對預設的 L2 差約 **0.0161%**。兩條訓練軌跡在第 4 步的深路 CE 差 0.468 nats，第 20 步差 0.0010 nats。分片留在基準程式，訓練入口沿用預設歸約。[分片基準程式](../results/diamondhill-perf/sharded_adam_probe.py) · [數值稽核](../results/diamondhill-perf/rocm/parity-communication-schedule-512/sharded-overlap/audit.json)

使用預設歸約，把微批提高到 32 列，每 GCD 累積兩次，全域批量仍為 524,288 tokens，路由目標仍以八列為單位。吞吐為 **295,603 tokens/s**，較兩次 16 列基準的均值快 **5.85%**，峰值配置顯存 **38.84 GiB／GCD**。第 2 步八個 rank 的完整更新狀態一致，與微批 16 比較的抽樣梯度相對 L2 差為 **0.225%**。這組讀數來自 20 步吞吐基準。[32 列結果](../results/diamondhill-perf/rocm/parity-communication-schedule-512/control-micro32/done.json) · [數值稽核](../results/diamondhill-perf/rocm/parity-communication-schedule-512/control-micro32/audit.json)

同一微批加上 `torchrun --numa-binding exclusive` 跑到 **297,415 tokens/s**，比未綁定高 **0.61%**。兩組第 2 步完整更新狀態逐位元一致。差距約等於微批 16 的預設複測波動。[NUMA 綁定讀數](../results/diamondhill-perf/rocm/parity-communication-schedule-512/affinity-micro32/done.json)

### 完整批量下的 RCCL 通道與歸約內平均

固定 DP8、每 GCD 微批 32 列、兩次梯度累積和每步 524,288 tokens。各組從同一份初始化出發，依相同順序讀入 7,340,032 個 FineWeb tokens。14 步取後 10 步的含迴圈吞吐。通道掃描由 RCCL 2.30.4 日誌確認實際通道數。[量測摘要](../results/diamondhill-perf/rocm/parity-dp8-collective-contention/summary.json) · [重跑命令與記錄](../results/diamondhill-perf/rocm/parity-dp8-collective-contention/)

| FP32 歸約設定 | 含迴圈吞吐 tokens/s |
| --- | ---: |
| 預設 16 通道 | 295,891／292,823／297,034 |
| 上限 4 通道 | 294,390／290,583 |
| 上限 8 通道 | 295,862／293,988 |
| 32 通道 | 294,059 |
| 預設通道，RCCL `AVG` | 295,499／297,152 |
| RCCL `AVG` 加梯度 bucket view 重用 | 293,103 |

RCCL `AVG` 按 DDP bucket 就緒順序非同步歸約，以同一個 FP32 集合操作計算平均。平均吞吐高 **0.36%**，小於預設複測間的波動。兩次 `AVG` 和 view 重用的第 2 步完整梯度、更新前後權重與 AdamW 動量皆和預設逐位元一致，14 步的深淺 CE、路由 BCE 和梯度範數也一致。view 重用的峰值配置顯存少 **0.98 GiB／GCD**。改動通道數後，第 2 步抽樣梯度與預設的相對 L2 差為 **0.0127%–0.0244%**。各設定的八個 rank 都通過組內完整更新狀態檢查。訓練入口使用預設 DDP。[實驗 hook](../results/diamondhill-perf/ddp_probe.py)

微批 32 的第 7 步追蹤約 1.74 秒。預設每 rank 的歸約核心時間有 **95.4%–97.6%** 與計算核心重疊。本地梯度完成時間跨 rank 相差 **10.11 ms**，最後一個 rank 完成梯度後還有 **2.20 ms** 的歸約，約單步 **0.13%**。在 `AVG` 追蹤中，最後一個微批的 FP32 標量乘法從每 rank **244 次、2.17–2.23 ms** 降到 **3 次、約 0.013 ms**。最後一個 rank 就緒後的歸約尾巴為 **2.25 ms**。比例由各核心的執行時間區間相交取得，包含通訊核心在 GPU 上等待其他 rank 的時間。各設定僅追蹤一步，吞吐取上表未追蹤的執行。[預設時間線](../results/diamondhill-perf/rocm/parity-dp8-collective-contention/trace-default/overlap.json) · [AVG 時間線](../results/diamondhill-perf/rocm/parity-dp8-collective-contention/trace-average/overlap.json)

## 單 GCD 與 RTX 4090 的完整更新時間線

在同一份 FineWeb 資料、相同權重初始化、512 列全域批量、8 列路由分組、上下文 1024 的動態 36 層訓練，兩邊都擷取第 5 步。MI250 用 48 列微批及 32 列尾批，RTX 4090 用 8 列微批。兩邊都用 BF16 計算與 FP32 AdamW。這是各裝置可用配方的比較。GPU 核心時間按核心名稱加總，整步時間取第 5 步訓練記錄。CUDA 匯出時間落在第 6 步。[MI250 時間線](../results/diamondhill-perf/rocm/parity-single-update-timeline/b48-amd/budget.json) · [4090 時間線](../results/diamondhill-perf/rocm/parity-single-update-timeline/b8-4090/budget.json) · [分析程式](../results/diamondhill-perf/web_kernel_budget.py)

| 第 5 步 | MI250 單 GCD | RTX 4090 |
| --- | ---: | ---: |
| 整步 | 12.62 s | 10.74 s |
| GEMM 核心累計 | 7.73 s | 6.91 s |
| 注意力核心累計 | 2.79 s | 1.17 s |

注意力的 **1.61 s** 差距相當於這一步整體差距的 **86%**。MI250 的 dK/dV、dQ、前向分別為 **1.28、0.85、0.60 s**。以實際微批 48 量 AOTriton 0.14.2b 的確定性分離反向，前反向合計由 **6.77 增至 8.94 ms**。兩版輸出與三項梯度對 FP32 的相對 L2 差均低於 0.26%。新 shim 明確設定零 dropout，初次測試的未初始化參數在修正後通過數值核對。[前反向實測](../results/diamondhill-perf/rocm/parity-single-update-timeline/aotriton-014/operators.json) · [新版本 shim](../results/diamondhill-perf/aotriton_v3.cc) · [AOTriton 0.14.2b](https://github.com/ROCm/aotriton/releases/tag/0.14.2b)

Wave64 候選將共用 KV 的四個查詢頭打包，測 30 組 tile 與波前配置，並在全可見區塊略過逐元素因果比較。微批 48、上下文 1024 的完整反向（含暫存及 dP 前處理）由 **5.25 降至 4.00 ms**。對 FP32 的 dQ、dK、dV 相對 L2 差分別為 **0.249%、0.246%、0.231%**。[Wave64 掃描結果](../results/diamondhill-perf/rocm/parity-single-update-timeline/wave64-causal-tiles/probe.json) · [核心及整步探針](../results/diamondhill-perf/packed_gqa_backward_probe.py)

同一搜尋在微批 32、16、8 的反向分別從 **3.58→2.74、1.92→1.49、1.08→0.86 ms**。精調 pipeline 後，微批 48／32 進一步到 **3.86／2.64 ms**。其中一個較大 dK/dV tile 會讀過序列末尾，已在搜尋與 Triton 核心加入整除檢查。重新掃描得出的配置通過完整 FP32 參照。[不同微批結果](../results/diamondhill-perf/rocm/parity-single-update-timeline/wave64-causal-tiles/smaller-batches.json) · [受限 pipeline 搜尋](../results/diamondhill-perf/rocm/parity-single-update-timeline/wave64-causal-tiles/pipeline.json)

512 列、8 次更新的同資料短測，原版為 **41.45k**，只換 CK 前向 **42.04k**，只換 48 列的 Wave64 反向 **43.10k**。精調反向同時用於 48 列和 32 列尾批時為 **43.66k tokens/s**，深淺留出 BPB 分別與原版差 −0.00160、−0.00123。各配置的 peak 分配顯存約 **47.98 GiB**。原版與精調短測使用不同 GCD，另有原版與單換 48 列反向的同 GCD 時間線對照。[8 步吞吐及留出集](../results/diamondhill-perf/rocm/parity-single-update-timeline/)

### 同資料量的 32 步驗證

三個 MI250 配方均訓練 **16,777,216** 個相同 tokens，保持相同初始化、全域批量和 WSD。前 8 步暖機後量後 24 步的訓練吞吐，排除單獨的留出集評估時間。留出集各列共 2,421,700 bytes。精調到 32 列尾批的配置目前走過 8 步短測。下表的 32 步 Wave64 配方只在微批 48 替換反向。[原版 32 步](../results/diamondhill-perf/rocm/parity-tail-micro-16m/b48-joint-gcd4/) · [Wave64 單獨](../results/diamondhill-perf/rocm/parity-single-update-timeline/b48-packed-16m/) · [Wave64 搭配 CK](../results/diamondhill-perf/rocm/parity-single-update-timeline/b48-packed-ck-16m/)

| 配方 | 訓練 tokens/s | 終點深／淺 BPB |
| --- | ---: | ---: |
| MI250 AOTriton 原版，HIP 4 | 41,344 | 2.36179／2.36617 |
| MI250 Wave64 反向，HIP 4 | 42,961 | 2.38944／2.38123 |
| MI250 Wave64 反向＋CK 前向，HIP 0 | 43,394 | 2.35360／2.35204 |
| RTX 4090，微批 16 與串流詞表 | 49,534 | 2.36530／2.36891 |

兩個調整配方分別快 **3.91%** 和 **4.96%**。終點 BPB 變動方向相反，零閾值的走深率也從原版的 8.38% 變為 0.00% 或 1.48%。這些讀數各用一個訓練種子，選擇器閾值未重校。保留兩個實驗入口，正式訓練入口沿用原核心。

用相同資料、初始化與全域批量重測 RTX 4090。微批 16 與串流詞表在 32 步達 **49,534 tokens/s／20.89 GiB**，高於原微批 8 的 48,828。最佳 MI250 長測是新 4090 參照的 **87.60%**，每秒仍差約 **6,140 tokens**。[4090 微批 16](../results/diamondhill-perf/rocm/parity-single-update-timeline/b16-4090-16m/) · [原微批 8](../results/diamondhill-perf/4090-fineweb/tail-micro-16m/)

在同一顆封裝的 HIP 2、3 上另外成對測 DP2，兩組每 rank 微批 32 且每步仍更新 524,288 tokens。精調 Wave64 反向由 **78,005 提至 80,325 tokens/s（+2.97%）**。兩組首步的完整梯度、權重與 AdamW 動量都在各自的兩個 rank 間一致，組間抽樣梯度相對 L2 差 **0.0621%**。10 步終點的深淺留出 BPB 差為 −0.02782、−0.02945。[DP2 原版](../results/diamondhill-perf/rocm/parity-single-update-timeline/dp2-base/) · [DP2 精調版](../results/diamondhill-perf/rocm/parity-single-update-timeline/dp2-pipeline/)

## CK 前向與精調 Wave64 反向

在既有訓練命令加入 `--gfx90a-attention wave64` 或 `--gfx90a-attention ck-wave64`，可選用精調 Wave64 反向，第二種也啟用 CK 前向。兩種都需要 `--aotriton-sequence-output` 及相應的 AOTriton shim，CK 配方使用測過的 FlashAttention 2.8.3 ROCm CK 擴充。gfx90a、BF16 等長因果注意力、1024 上下文、12 個 Q 頭和 3 個 KV 頭、頭寬 64 及 32／48 列微批是新路徑的適用形狀。其餘形狀透過現有分派，預設命令沿用 AOTriton。選用項目寫入執行的設計檔，權重鍵和 optimizer 格式相同。[訓練選項](../native_reader_web_train.py) · [分派](../native_reader_aotriton.py) · [Wave64 實作](../native_reader_wave64_attention.py)

HIP 4 的普通詞表訓練入口每步 131,072 tokens，5 步取末 3 步。原版、`wave64`、`ck-wave64` 分別為 **41.23k、42.68k、43.69k tokens/s**，峰值配置顯存約 55.51 GiB。另追蹤一個包含 48 列及 16 列微批的更新，分別記到 39 次 CK 前向與新 dQ、dK/dV，以及 39 次 AOTriton 前向與原 dQ、dK/dV。這驗證大微批使用新核心，16 列尾批走原路徑。[正式入口短測](../results/diamondhill-perf/rocm/parity-attention-two-seeds/) · [尾批回退時間線](../results/diamondhill-perf/rocm/parity-attention-two-seeds/entry-fallback-trace/dispatch.json)

兩種額外反向排程以 48 列微批量測。讓 dQ、dK/dV 分兩條 stream，反向 **3.89→3.84 ms**，梯度逐位元一致。從 dQ 核心用 FP32 atomic 更新 dK/dV 的九種配置，最快 **10.79 ms**，相對 FP32 參照的誤差與分離版接近，但重跑的 dK/dV 有小幅浮點差。單 GCD 訓練維持依序執行分離反向。[雙 stream](../results/diamondhill-perf/rocm/parity-attention-two-seeds/fused-kv/streams.json) · [atomic 對照](../results/diamondhill-perf/rocm/parity-attention-two-seeds/fused-kv/operators.json)

保留同一全域批量，把深淺路徑共用的末三層合併到同一個批次，HIP 0 短測為 **43.61k**，同卡分開執行為 **43.78k tokens/s**。合併的第一輪訓練步完整，但留出評估遇到 Dynamo 的重編譯上限，重測只在該探針提高上限。重測的深淺 BPB 分別高 0.00341、0.00534。對原本 32／48 形狀的 Q、KV、Gate/Up 和 Down 投影重掃 hipBLASLt，符合替換門檻的演算法只有一項，按實際呼叫次數折算每步約省 **0.06 ms**。[尾段合批](../results/diamondhill-perf/rocm/parity-attention-two-seeds/379-retry-short-joined/) · [投影掃描](../results/diamondhill-perf/rocm/parity-attention-two-seeds/projection-lt/operators.json)

HIP 6 的短測固定每步 512 列和詞表分塊 8192，48＋32 列配方為 **43.82k tokens/s／47.12 GiB**。56＋8 列把梯度累積由 11 次降至 10 次，原本為 **42.20k**，經該形狀的 hipBLASLt 搜尋後為 **43.09k tokens/s／53.89 GiB**。兩組仍以每 8 列建立路由目標。[較寬微批短測](../results/diamondhill-perf/rocm/parity-attention-two-seeds/379-tuned-micro56/) · [56 列演算法搜尋](../results/diamondhill-perf/rocm/parity-attention-two-seeds/projection-lt-micro56/operators.json)

### 兩個種子的同卡配對

每組用相同初始化、同一份 **16,777,216 tokens**、相同 WSD、詞表分塊 16384 與 48＋32 列微批。新路徑同時替換主微批與尾批的注意力。379 的原版讀數取 HIP 4 先前的相同配方，211 的原版與新路徑在 HIP 2 連續執行。兩次配對分別比較後 24 步的訓練吞吐，評估時間另計。[成對執行記錄](../results/diamondhill-perf/rocm/parity-attention-two-seeds/) · [重跑命令](../results/diamondhill-perf/rocm/parity-attention-two-seeds/reproduce-pairs.sh)

| 種子 | 原版 tokens/s | CK＋精調 Wave64 tokens/s | 增幅 | 終點深／淺 BPB 變化 |
| --- | ---: | ---: | ---: | ---: |
| 379 | 41,344 | 43,803 | +5.95% | +0.00979／+0.00485 |
| 211 | 41,691 | 44,190 | +5.99% | +0.01996／+0.01859 |

種子 379 與同種子的 RTX 4090 比較達 **88.43%**，仍差 **5,731 tokens/s**。兩個種子的留出集 BPB 都升高，現有實驗保留選用方式，正式訓練的預設分派維持原核心。[兩種子的吞吐與數值核對](../results/diamondhill-perf/paired-throughput.json)

## 因果注意力工作群組排序與詞表排程

CK 前向加 Wave64 反向的更新另追蹤第 5 步。單步由原版的 **12.62 降至 11.92 秒**，注意力累計 **2.79 → 2.09 秒**，GEMM 為 **7.73 → 7.74 秒**。詞表交叉熵前反向仍佔 **0.54 秒**。這兩份時間線各取同形狀的一次更新，整體吞吐與留出集採前節的 32 步測量。[新時間線](../results/diamondhill-perf/rocm/parity-joint-vocab-ce/optimized-trace/budget.json) · [原版時間線](../results/diamondhill-perf/rocm/parity-single-update-timeline/b48-amd/budget.json)

種子 211 用相同資料、全域批量和 WSD 拆開前向與反向替換。基準、Wave64 反向和 CK 搭配 Wave64 均在 HIP 2 執行，單換 CK 在 HIP 0 執行。各組取 32 步的後 24 步，評估時間另計。

| 211 配方 | 訓練 tokens/s | 終點深／淺 BPB |
| --- | ---: | ---: |
| AOTriton | 41,691 | 2.34811／2.34787 |
| CK 前向，AOTriton 反向 | 41,797 | 2.35637／2.36482 |
| AOTriton 前向，Wave64 反向 | 43,790 | 2.34911／2.34823 |
| CK 前向，Wave64 反向 | 44,190 | 2.36807／2.36646 |

單換 Wave64 反向的留出 BPB 最接近原版。這是種子 211 的配對結果。[單項替換的曲線及驗證集](../results/diamondhill-perf/rocm/parity-attention-factorial-211/) · [原版與組合讀數](../results/diamondhill-perf/rocm/parity-attention-two-seeds/)

在 50,257 詞的交叉熵微基準，原版 8,192／16,384 列為 **4.17／8.28 ms**。一次載入完整列並寫出 loss 與梯度，最快為 **8.12／16.25 ms**。沿用原版的線上正規化順序，分開輸出梯度的配置為 **4.28／8.54 ms**，全部 loss 和抽樣梯度逐元素一致。[詞表微基準](../results/diamondhill-perf/rocm/parity-joint-vocab-ce/operators.json) · [核心](../results/diamondhill-perf/joint_vocab_ce_probe.py)

在 HIP 4 用固定 512 列更新，串流詞表原版、拆開交叉熵與 GEMM 同 stream、雙 stream 重疊分別為 **41,581、41,580、41,508 tokens/s**。三組第一步的完整梯度、權重及 AdamW 動量逐位元一致，六步的訓練指標一致。雙 stream 較相同核心的單 stream 多分配 **1.54 GiB**。[整步對照](../results/diamondhill-perf/rocm/parity-vocab-stream-overlap/) · [重疊實作](../results/diamondhill-perf/vocab_stream_overlap_probe.py)

hipBLASLt 針對兩個微批枚舉資料型態相容的演算法，逐形狀和 32 MiB 工作區過濾，每個投影方向量 538 到 1,788 個候選。48 列的投影沒有跨過 1.5% 的替換門檻。16,384 列詞表輸入梯度由 **9.69 降到 8.97 ms**，前向和權重梯度也有局部收益。加入新詞表表格後，HIP 0 六步配對從 **41,374 升到 41,624 tokens/s**，首步梯度改變，留出深／淺 BPB 分別增加 **0.00351／0.00127**。[掃描與訓練對照](../results/diamondhill-perf/rocm/parity-gemm-all-algorithms/) · [hipBLASLt 延伸 API](https://rocm.docs.amd.com/projects/hipBLASLt/en/develop/reference/ext-reference.html)

Wave64 保持每個 tile 的浮點算式，將工作群組按每 16 個樣本與 KV 頭的配對重排。dQ 優先派發序列後段，dK/dV 優先派發序列前段。以訓練的 Q/K head-major 和交錯 V stride 量測，48 列 dQ **1.247 → 1.166 ms**、dK/dV **2.545 → 2.152 ms**，32 列為 **0.853 → 0.789**、**1.743 → 1.463 ms**。12 個排序配置的三項梯度均與原 Wave64 逐元素一致。[實際 strides 的算子結果](../results/diamondhill-perf/rocm/parity-attention-tile-order/training-layout.json) · [工作群組排序程式](../native_reader_wave64_attention.py)

HIP 6 的同卡八步由 **43,676 增到 43,914 tokens/s（+0.54%）**，兩種順序的首步完整狀態、八步訓練指標與終點留出集 BPB 相同。在 HIP 4 和 HIP 6 另外各追蹤同形狀的第 5 步，429 個 dK/dV 核心累計 **1,053.63 → 888.53 ms**、dQ **510.06 → 474.42 ms**。追蹤是不同 GCD 的單步，速度主讀數使用同卡未追蹤執行。[八步配對與時間線](../results/diamondhill-perf/rocm/parity-attention-tile-order/)

採用新排序再掃 30 組 tile 與 pipeline 設定。dQ 的最快形狀與現行配置相同，兩個微批的 dK/dV 使用 3 個 pipeline stages 都只再快不到 0.5%。最快組合含 delta 前處理，48／32 列的完整反向為 **3.42／2.31 ms**，三項梯度對 FP32 參照的相對 L2 差均小於 0.25%。主測量使用原 tile 和 stage 數。[重排後的形狀搜尋](../results/diamondhill-perf/rocm/parity-attention-tile-order/grouped-tile-search.json)

保留 AOTriton 前向，用正式 `--gfx90a-attention wave64` 分派重跑兩個種子。每個種子使用同一份初始權重、微批 48＋32、16,777,216 個 tokens 和既有 WSD，取後 24 步的訓練吞吐。第一條 32 步命令載入了舊探針內建的核心，已從排序結果中排除。

| 種子與 GCD | 原版 AOTriton tokens/s | AOTriton 前向＋排序後 Wave64 反向 tokens/s | 終點深／淺 BPB 變化 |
| --- | ---: | ---: | ---: |
| 211，HIP 2 | 41,691 | 44,349（+6.37%） | +0.00101／+0.00036 |
| 379，HIP 4 | 41,344 | 44,078（+6.61%） | +0.02649／+0.01740 |

只比較 211 的兩種 Wave64 順序，**43,790 → 44,349 tokens/s（+1.28%）**。首步完整梯度、更新前後權重和 AdamW 動量逐位元一致，九個訓練記錄點以及四次留出評估完全相同。對 AOTriton 反向的 BPB 則依種子而異。重排後的實作仍由 Wave64 選項啟用。379 同資料和初始化的 RTX 4090 為 **49,534 tokens/s**，MI250 達 **88.99%**，仍差約 **5,456 tokens/s**。[兩種子結果、稽核與重跑指令](../results/diamondhill-perf/rocm/parity-attention-tile-order/summary.json) · [排除紀錄](../results/diamondhill-perf/rocm/parity-attention-tile-order/excluded-inline-kernel-211/provenance.json)

## 保留 AOTriton 梯度算序的 Wave64 反向

以 379 為對照，只換排序後的 Wave64 dQ 時，首步完整更新、共同訓練記錄和四次留出集結果都與原版相同。只換 dK/dV 則重現同時替換三項梯度的結果，終點深／淺 BPB 由 **2.36179／2.36617** 升至 **2.38829／2.38358**。新版本保留 AOTriton 在各 KV 頭內的 FP32 加總順序。48／32 列的完整注意力反向由 **5.30 → 3.52 ms** 和 **3.60 → 2.34 ms**，三項梯度全部逐位元一致。早期排程搜尋曾因無法整除工作量而越界，重測在發射前檢查整除條件。[隔離實驗](../results/diamondhill-perf/rocm/parity-gradient-isolation-379/) · [算子對照](../results/diamondhill-perf/rocm/parity-aotriton-schedule/integrated.json) · [實作](../native_reader_wave64_attention.py)

| 同 GCD 的 32 步配對 | 原版 tokens/s | 新版 tokens/s | 增幅 |
| --- | ---: | ---: | ---: |
| 211，HIP 2 | 41,691 | 44,329 | +6.33% |
| 379，HIP 4 | 41,344 | 43,916 | +6.22% |

兩個種子各使用 16,777,216 個相同的訓練 tokens，取後 24 步吞吐。每組首步完整梯度、更新前後權重和 AdamW 動量逐位元一致，共同記錄的九個訓練步及四次留出集評估完全相同。379 達同資料與初始化的 RTX 4090 基準 **88.66%**。新配置使用 `--gfx90a-attention wave64-serial-kv`。六步普通訓練入口亦通過首步及訓練記錄核對。另用 48＋16 列追蹤，分別確認新版與 AOTriton 尾批回退。[吞吐及數值摘要](../results/diamondhill-perf/rocm/parity-aotriton-schedule/summary.json) · [核心分派追蹤](../results/diamondhill-perf/rocm/parity-aotriton-schedule/entry-fallback/dispatch.json)

## 新版反向下的 RCCL 協定與末段 bucket

新版注意力以同一份 FineWeb、每次更新 524,288 tokens、每 rank 微批 32 列、FP32 梯度歸約重測。HIP 0、1 的 DP2 首尾預設為 **79.31k／78.92k tokens/s**，強制 Simple／LL／LL128 為 **79.24k／78.71k／78.66k**，把歸約延到最後一個 bucket 才開始為 **78.94k**。預設重疊比延後平均快 0.21%，小於兩次預設的差距。每組八步、後五步計時。日誌確認最大 bucket 各自用了指定協定，預設為 Ring/Simple。[DP2 通訊讀數及稽核](../results/diamondhill-perf/rocm/parity-rccl-protocol-dp2/summary.json) · [重跑命令](../results/diamondhill-perf/rocm/parity-rccl-protocol-dp2/reproduce.sh)

HIP 2–5 的 DP4 用同一進程交錯執行正常重疊、延後、延後、正常重疊，四個區塊共量 16 步。正常與延後為 **158.39k／158.62k tokens/s**；四個配對區塊的步時差跨越正負。正常 DDP 的獨立對照為 **159.21k**。上述 DP2 與 DP4 各組在第 2 步的完整梯度、更新前後權重和 AdamW 動量相符，各組的訓練記錄也與各自預設一致。[DP4 交錯與獨立對照](../results/diamondhill-perf/rocm/parity-rccl-overlap-dp4/) · [排程探針](../results/diamondhill-perf/ddp_probe.py)

HIP 6、7 另外把 **147.24 MiB** 的綁定詞嵌入 bucket 切成四段，非追蹤整步由 **79.23k → 79.31k tokens/s**。在兩份第 5 步時間軸用兩 rank 中最晚的詞嵌入梯度加總當起點，歸約尾端由 **1.67 → 2.28 ms**，約佔單步的 0.025%／0.035%。跟著通訊 future 執行的記憶體複製也落在反傳標記內，因此這裡以實際梯度加總作時間錨點。兩組第 2 步的完整更新狀態與八步訓練記錄一致。[拆桶實測及原始時間軸](../results/diamondhill-perf/rocm/parity-rccl-trace-dp2/) · [時間軸分析](../results/diamondhill-perf/ddp_overlap_trace.py)

同一對 GCD 的 147 MiB FP32 獨立測試中，all-reduce、reduce-scatter 加 all-gather、broadcast 分別為 **1.21、1.54、1.09 ms**。前兩項核對全 rank 歸約結果，broadcast 核對來源 rank。訓練已關閉每步的 DDP buffer broadcast，建立模型時仍由 DDP 同步參數。強制 RCCL Copy Engine 在獨立程序發生段錯誤，僅開啟該路徑及 CTA 策略時則記錄回退至一般 RCCL kernel。完整批量的訓練使用預設 DDP。較小的 65,536 tokens／步仍可參考先前 DP8 關閉重疊導致的 **5.8%** 吞吐差距。[獨立通訊與回退日誌](../results/diamondhill-perf/rocm/parity-rccl-copy-engine-dp2/) · [小批量對照](../results/diamondhill-perf/rocm/parity-web-dp8-deferred/)

## 較大微批與 Tensile GEMM 掃描

`wave64-serial-kv` 新增 56、64 列的注意力反向分派。獨立 BF16 算子由 **6.14 → 4.15 ms**、**6.97 → 4.59 ms**，dQ、dK、dV 均逐位元一致。完整訓練為每次更新 524,288 tokens，八步取後五步，詞表分塊 8192。56 和 64 各自在同一顆 GCD 比較，只切換注意力反向。56 列配置的 8 列尾批走原 AOTriton。兩組各自的首步完整梯度、更新前後參數和 AdamW 動量、八步訓練指標及兩次留出評估全部相等。[量測與重跑命令](../results/diamondhill-perf/rocm/parity-large-exact/) · [反向實作](../native_reader_wave64_attention.py)

| 微批 | 原版 tokens/s | 新版 tokens/s | 增幅 | 新版峰值配置 |
| --- | ---: | ---: | ---: | ---: |
| 56 | 40,708 | 43,041 | +5.73% | 53.99 GiB |
| 64 | 39,129 | 42,261 | +8.00% | 60.66 GiB |

相同 HIP 0 的 48 列、8192 詞表分塊配置達 **43,066 tokens/s／47.21 GiB**。56 列加大詞表分塊至 16384 後為 **43,243／54.78 GiB**，比同形狀的 8192 版本略快。主吞吐參照仍是 48 列搭配 16384 詞表分塊。[48 列配對](../results/diamondhill-perf/rocm/parity-large-exact/b48/done.json) · [56 列較大詞表分塊](../results/diamondhill-perf/rocm/parity-large-exact/b56-h16/done.json)

正式入口新增選用的 `--stream-vocab-head`，將之前的詞表探針接進訓練。每塊立即算 loss 與梯度並釋放 logits，沿用原本的微批 loss 比例和 FP32 梯度加總順序。普通入口配 8192 詞表分塊，在 56 列微批的短路徑前向達 61.5 GiB 配額而中止。啟用後，56＋8 列的四步跑完，峰值配置為 **52.94 GiB**，追蹤在 56 列使用新版反向、8 列走 AOTriton。64 列的八步重播為 **42,134 tokens/s／60.66 GiB**，與原先探針的首步完整更新、八步記錄及兩次留出評估相等。[正式入口](../native_reader_web_train.py) · [詞表梯度](../native_reader_web_vocab.py) · [56＋8 列分派](../results/diamondhill-perf/rocm/parity-large-exact/entry56-stream/dispatch.json)

另做 DP2 四步配對，每個 rank 32 列微批、每步 131,072 tokens。首步只走深路徑，後三步走雙路徑。逐塊詞表的峰值配置從 **39.13 降至 33.67 GiB／GCD**，第 2 步完整梯度、更新前後權重和 AdamW 動量跨 rank 及組間逐位元相同，四步訓練記錄相等。[正式入口及 DP2 稽核](../results/diamondhill-perf/rocm/parity-large-exact/summary.json) · [DP2 重跑命令](../results/diamondhill-perf/rocm/parity-large-exact/verify-dp2.sh)

以 PyTorch 程序實際載入的 `librocblas.so.5.7` 枚舉 32／48 列的 24 個投影 GEMM，並量 8192／16384 列的詞表前向。48 列的投影均未達 1.5% 替換門檻。在詞表前向，16384 列由 **11.41 → 10.58 ms**，8192 列由 **5.73 → 5.29 ms**。只替換詞表前向後，HIP 6 的六步配對為 **44,128 → 44,362 tokens/s（+0.53%）**。首步抽樣梯度相對 L2 差為 **0.0690%**，深／淺留出 BPB 改變 **+0.00146／−0.00051**。新表格留在實驗輸出。先前掃描誤載入另一個同名 rocBLAS 映像，導致投影解法索引無法重播，該次輸出已排除。掃描程式改為重用 PyTorch 載入的單一映像。[Tensile 掃描及整步重播](../results/diamondhill-perf/rocm/parity-tensile-solutions/) · [rocBLAS 解法 API](https://rocm.docs.amd.com/projects/rocBLAS/en/latest/reference/beta-features.html)

AOTriton 前向另掃 query tile、waves、V 預載及持續執行工作群組數。48／32 列的最快逐位元相等組為 **1.45 → 1.32 ms** 與 **0.99 → 0.90 ms**，輸出及 LSE 都相等。獨立 JIT 重播搭配原有反向，在同一顆 GCD 的六步整組為 **44,156 → 44,226 tokens/s（+0.16%）**，首步完整更新、六步訓練指標與留出集逐項相符。JIT 路徑保留於探針中，依賴固定的 AOTriton 0.11.2b 原始碼。[前向搜尋與整步驗證](../results/diamondhill-perf/rocm/parity-aotriton-forward-tiles/) · [搜尋與重播摘要](../results/diamondhill-perf/rocm/parity-large-exact/summary.json)

同一批資料、同樣每步 524,288 tokens，在乾淨 4090 另外剖析微批 16 的第 5 步，與既有 MI250 微批 48 的單步剖析並列。兩顆裝置各用適合顯存的微批和詞表分塊。MI250／4090 的 GEMM 為 **7.69／6.79 秒**，注意力為 **2.04／1.19 秒**，詞表交叉熵為 **0.54／0.34 秒**。GEMM 與注意力在這一對時間軸各有約 **0.9 秒**的差距。正式吞吐比較採獨立的未追蹤 32 步結果。[4090 時間軸](../results/diamondhill-perf/4090-fineweb/b16-full-batch-timeline/budget.json) · [MI250 時間軸](../results/diamondhill-perf/rocm/parity-aotriton-schedule/trace-serial-kv/budget.json)

## DP4 詞表顯存與注意力反向布局

在同一組 HIP 2–5，比較正式訓練入口的詞表串流。每步 524,288 tokens，前四步暖機，後八步計時，詞表分塊 16384。每個 rank 分配 128 列，微批 48 的順序為 48＋48＋32。所有同微批配對的第 2 步完整梯度、更新前後權重和 AdamW 動量跨 rank 及配置逐位元相等。十二步訓練記錄和第 6、12 步留出評估也相等。[DP4 讀數與數值稽核](../results/diamondhill-perf/rocm/parity-dp4-stream-head/summary.json) · [重跑命令](../results/diamondhill-perf/rocm/parity-dp4-stream-head/reproduce.sh)

| 每 rank 微批 | 詞表串流 | 訓練 tokens/s | 峰值配置／GCD |
| --- | --- | ---: | ---: |
| 32 | 關 | 159,594 | 38.84 GiB |
| 32 | 開 | 158,348 | 34.45 GiB |
| 48 | 關 | 161,069 | 55.51 GiB |
| 48 | 開，兩次重測 | 161,900／160,630 | 47.98 GiB |

微批 48 的串流平均 **161,265 tokens/s**，與同微批無串流相差約 **0.12%**，峰值配置省 **7.53 GiB／GCD**。和微批 32 無串流相比，微批 48 的兩份留出 BPB 終點差為 **+0.00246／+0.00347**，這個比較同時改變了微批形狀及加總順序。[曲線及配置](../results/diamondhill-perf/rocm/parity-dp4-stream-head/)

單 GCD 對 32／48 列掃 dQ tile、工作群組分派、dK/dV 的 key tile 寬度、迴圈展開及矩陣布局。48 列現行 dQ 為 **1.16 ms**、dK/dV 為 **2.22 ms**，在各自的原版梯度逐位元門檻下仍最快。加寬至 64 欄且轉置累積器後，48 列 dK/dV 同樣逐位元相等，為 **2.22 ms**。拆開兩項梯度令各核心暫存器較少，48 列合計 **2.21 → 2.53 ms**，32 列 **1.47 → 1.87 ms**。將上游梯度複製成 head-major，或與 delta 前處理融合，亦增加完整反向時間。這些替代路徑留在探針中。[反向算子摘要及原始讀數](../results/diamondhill-perf/rocm/parity-attention-wide-tiles/summary.json) · [實驗核心](../results/diamondhill-perf/attention_kv_layout_kernels.py)

以硬體計數器比較 48 列、未轉置的 32／64 欄 dK/dV。兩者計到相同的 BF16 MFMA 指令數。64 欄的外部讀取約 **312 MiB**，32 欄約 **361 MiB**，L2 命中率由 **85.9% 降至 78.0%**，耗時由 **2.22 增至 2.66 ms**。計數使用三次 dispatch 的中位數，記憶體和矩陣核心用兩趟分開量測。[原始計數 CSV](../results/diamondhill-perf/rocm/parity-attention-wide-tiles/) · [ROCm 硬體計數工具](https://rocm.docs.amd.com/en/latest/components/profiling-tools-selection.html)

## DP8 歸約啟動時機與直接 peer read

沿用正式 36 層 FineWeb 雙路徑的串流詞表及 FP32 DDP bucket，在八個 GCD 上比較即時歸約及分別延後 4、12、40 個就緒訊號。所有梯度先除以 rank 數，再以相同順序做 RCCL all-reduce。兩種全域批量皆使用各自相同的初始化和資料順序。每組 28 步，計時略過前四步及第六步的狀態稽核。兩種批量的逐步 loss、梯度範數、留出 BPB，以及第六步的完整梯度、權重與 AdamW 動量均與預設逐位元一致。[整步讀數與數值驗證](../results/diamondhill-perf/rocm/parity-collective-scheduler/summary.json) · [重跑命令](../results/diamondhill-perf/rocm/parity-collective-scheduler/reproduce.sh)

| 每步 tokens | 即時，同進程 | 延後 4 | 延後 12 | 延後 40 |
| ---: | ---: | ---: | ---: | ---: |
| 524,288 | 307.34k | 310.04k | 305.66k | 304.72k |
| 65,536 | 228.95k | 215.03k | 186.41k | 171.21k |

同進程掃描的延後設定各有 2–4 個計時步。預設 DDP 的第一組獨立對照為 308.35k／221.61k tokens/s。大批量固定延後 4 個 bucket 重測是 **306.93k**，相鄰的獨立預設為 **307.02k**。小批量固定延後 40 個 bucket 重測是 **217.62k**，相鄰的獨立預設為 **224.28k**，差約 −3.0%。這四組各有 23 個計時步，並通過同一套數值稽核。正式入口沿用預設 bucket 與反向重疊。[整步曲線及完整稽核](../results/diamondhill-perf/rocm/parity-collective-scheduler/)

單進程 HIP 探針對照 RCCL 2.30.7、直接讀取各 peer、分片直接讀取後用 peer gather，以及 `hipMemcpyPeerAsync` 搬入本地分片後歸約和回收。均先做 257 元素及常用桶大小的三次 rank 編碼整數驗算和一次 FP64 參照驗算。下表使用最後完成裝置的每次總耗時，取 20 次的中位數，另在另一條 stream 同時執行實際 FFN 形狀的 BF16 GEMM。直接讀取取已掃 block 數中的最快值。[HIP 探針](../results/diamondhill-perf/peer_read_collectives.cc) · [計時與重跑命令](../results/diamondhill-perf/rocm/parity-collective-scheduler/) · [HIP 串流和事件](https://rocm.docs.amd.com/projects/HIP/en/latest/how-to/hip_runtime_api/asynchronous.html)

| 147 MiB 加 BF16 GEMM | RCCL | 直接 peer read 最快 | HIP peer copy |
| --- | ---: | ---: | ---: |
| 雙 GCD，同封裝 | 2.72 ms | 2.84 ms | 3.59 ms |
| 雙 GCD，跨封裝 | 5.99 ms | 5.35 ms | 8.18 ms |
| 四 GCD，跨封裝 | 5.20 ms | 5.87 ms | 6.86 ms |

同封裝的 1 MiB 歸約單測有 0.077 → 0.023 ms 的改善，與 GEMM 同跑的差距約 0.012 ms。跨封裝雙 GCD 的 147 MiB 改善屬單進程讀數，包含跨裝置 event 及核心競爭，尚未涵蓋多進程 IPC 或 DDP bucket 整合。四 GCD 同時跑 GEMM 時，直接讀取的 147 MiB 路徑比 RCCL 多 0.68 ms，正式入口維持 RCCL。

### 綁定詞表梯度桶的集合通訊

在 DiamondHill 的八個 GCD 上固定每步 524,288 tokens、每 rank 微批 32 列、兩次梯度累積、FP32 歸約和 seed 379，以串流詞表與融合 Query RoPE 的 36 層動態訓練重測。兩種兩階段通訊只替換 **147.24 MiB** 的綁定詞表桶，較早就緒的桶照常與反向重疊。每組執行 16 步，略過前四步後量 12 步。每組均核對第 4 步八個 rank 的完整裁切後梯度、更新前後權重、AdamW 動量在組內逐位元一致。[重跑命令](../results/diamondhill-perf/rocm/parity-tied-bucket-collectives/reproduce.sh) · [整步讀數](../results/diamondhill-perf/rocm/parity-tied-bucket-collectives/summary.json) · [RCCL 集合通訊](https://rocm.docs.amd.com/projects/rccl/en/latest/api-reference/api-library.html)

| DP8 配置 | tokens/s | 較預設均值 |
| --- | ---: | ---: |
| 預設 FP32 All-reduce，首尾各一輪 | 307,622／307,045 | — |
| 詞表桶 Reduce + Broadcast | 305,316 | −0.66% |
| 詞表桶 Reduce-scatter + All-gather | 307,481 | +0.05% |
| 大桶分段 All-reduce，分段上限 32 MiB | 304,419 | −0.95% |

預設兩輪的第 4 步完整狀態、逐步訓練指標及留出 BPB 逐位元一致。另起兩步短跑，在同一份初始化核對第一次更新。三個替代方案均改變了完整梯度、權重和 AdamW 動量雜湊，第 1 步抽樣梯度的相對 L2 差分別為 `5.1e-12`、`6.5e-10`、`1.5e-9`。16 步測試的第 4 步抽樣梯度相對 L2 差為 7.33%、7.33%、47.46%，反映多次更新後的軌跡差。Reduce-scatter + All-gather 的吞吐落在首尾預設之間，正式入口延用預設 FP32 All-reduce。[數值稽核摘要](../results/diamondhill-perf/rocm/parity-tied-bucket-collectives/summary.json)

RCCL 2.30.4 在同八個 GCD 的獨立 FP32 測試中，147 MiB 的 All-reduce、Reduce + Broadcast、Reduce-scatter + All-gather 分別為 **2.069、2.844、2.174 ms**。單做 Broadcast 為 **1.423 ms**，核對的是來源 rank 的複製。兩種兩階段歸約在 1、25、147 MiB 均通過 rank 編碼的逐元素整數驗算，隨機輸入相對 FP32 All-reduce 的 L2 差小於 `7.4e-8`。[獨立集合通訊記錄](../results/diamondhill-perf/rocm/parity-tied-bucket-collectives/micro/)

## BF16 投影 GEMM 後端補查

對實際 32／48 列微批的 24 個投影 GEMM 及三個詞表算子做獨立重播。PyTorch 內建 CK 入口拒絕所有 27 個形狀。預設或 hipBLASLt 的最大局部差異為 32 列 `kv-dw` 快約 2%，BF16 輸出有少量變化。另寫的 Triton 分組及 split-K 路徑共量 12 個常見投影方向，各自最快結果仍比正式 TunableOp 版本慢 18%–34%。正式訓練保留現行調優表。[後端與算子讀數](../results/diamondhill-perf/rocm/parity-alternate-wave64-gemm/) · [Triton 探針](../results/diamondhill-perf/grouped_wave64_gemm_probe.py)

## 獨立編譯 CK 與 FFN 反向融合

用 DiamondHill 已安裝的 ROCm 標頭直接建立 gfx90a BF16 CK 核心，重新覆蓋 32／48 列微批的 24 個投影形狀。前向的最快候選比訓練調優表慢 8%–18%。有些長 K 權重梯度在直接寫回時工作群組不足。改用最多 32 片的 FP32 split-K 並轉回 BF16，八種權重梯度仍慢 71%–87%，查詢與 KV 的部分配置有重跑差異。所有計時的算子均核對了抽樣 FP32 矩陣乘積。[重跑命令與完整讀數](../results/diamondhill-perf/rocm/parity-explicit-ck-gemm/) · [CK GEMM 說明](https://github.com/ROCm/composable_kernel/blob/develop/example/ck_tile/03_gemm/README.md)

把 FFN down-projection 輸入梯度和 SwiGLU 反向融合，保留中間 BF16 捨入。32／48 列的最佳融合讀數為 **1.67／2.50 ms**，現行分開執行為 **1.36／2.02 ms**。兩個形狀的梯度相對 L2 差皆小於 `3.4e-5`。投影與 SwiGLU 的正式分派沿用原版。[融合算子讀數](../results/diamondhill-perf/rocm/parity-query-rope-fusion/swiglu-derivative.json) · [探針](../results/diamondhill-perf/swiglu_derivative_gemm_probe.py)

## Query RoPE 反向與 dQ 寫回融合

在 32／48 列微批的因果注意力中，把 Query 的 RoPE 反轉與轉排放進 dQ 寫回。獨立算子含 dK、dV、dQ 及轉排，由 **2.54→2.34 ms／3.81→3.53 ms**，三項梯度均逐位元一致。一次使用 FP32 相位及指定 FMA 的完整更新追蹤，確認原有 429 次獨立 Query 反轉與轉排已消失。這份追蹤與舊時間線使用不同 GCD，整步速度以下方同卡讀數為準。[算子配對](../results/diamondhill-perf/rocm/parity-query-rope-fusion/operator.json) · [融合追蹤](../results/diamondhill-perf/rocm/parity-query-rope-fusion/trace-exact-fma/)

將融合放進區域編譯後，首層的 Query、Key 與注意力輸出曾出現差異，Value 及各 tensor 的 strides 相同。訓練前預先轉換 RoPE 相位至 BF16 後，首批 FineWeb 片段的 39 次區塊輸出逐位元相同。在 HIP 6 同一資料和種子的八步對照，取後五步，從 **44,131 提至 44,478 tokens/s（+0.79%）**。首步完整梯度、更新前後參數、AdamW 動量與共同記錄的訓練指標完全相同。初版快取同時用於留出評估，深、淺 BPB 分別偏離 **−7.64e-7、+3.63e-7**。把相位快取和融合限制在有梯度的訓練路徑後，獨立重測的第八步完整梯度、更新前後參數、AdamW 動量和留出評估均與預設相同。八步結果只涵蓋種子 379，融合配方保留在探針入口。[逐層核對](../results/diamondhill-perf/rocm/parity-query-rope-fusion/layer-cached-phase.json) · [同卡基準與第八步數值稽核](../results/diamondhill-perf/rocm/parity-query-rope-fusion/summary.json)

另以 Inductor 的 pointwise autotune 做八步短測，速度為 **44.02k tokens/s**，且首步梯度有差異。實驗採另一顆 GCD，保留為初篩結果。[短測數據](../results/diamondhill-perf/rocm/parity-query-rope-fusion/pointwise-379/)

兩個種子的 32 步配對使用同一資料、512 列全域批量、48＋32 列微批和 8 列路由分組。每一對在同一 GCD 計時，種子 379 先量預設，211 先量融合。各取後 24 步。首步完整梯度、參數與 AdamW 動量逐位元一致，九個共同訓練記錄和四次留出評估均相同。[32 步配對摘要](../results/diamondhill-perf/rocm/parity-query-rope-fusion/full32-summary.json)

| 配對 | 預設 tokens/s | Query RoPE 融合 tokens/s | 增幅 |
| --- | ---: | ---: | ---: |
| 379，HIP 6 | 43,997 | 44,378 | +0.87% |
| 211，HIP 2 | 44,300 | 44,535 | +0.53% |

379 以 RTX 4090 的同模型、同種子和資料對照 **49,534 tokens/s**，達其 **89.59%**，仍相差 **5,156 tokens/s**。各裝置沿用各自微批設定。[4090 原始讀數](../results/diamondhill-perf/rocm/parity-single-update-timeline/b16-4090-16m/)

正式訓練入口新增選用的 `--wave64-query-rope`，搭配 `--compile-projections --gfx90a-attention wave64-serial-kv`。32／48 列訓練微批使用融合，留出評估及其餘微批沿用原分派。正式旗標以種子 379 驗證八步，首步完整更新、共同訓練指標和留出結果與對照相同。DP2 四步另測每 rank 48＋16 列，兩個 rank 的首步梯度、參數和 AdamW 動量均與對照逐位元相同，留出結果一致。相位快取不寫入 checkpoint，原有權重鍵可在兩種配置間嚴格載入。[訓練入口](../native_reader_web_train.py) · [原生入口八步驗證](../results/diamondhill-perf/rocm/parity-query-rope-fusion/native-379/) · [DP2 尾批驗證](../results/diamondhill-perf/rocm/parity-query-rope-fusion/native-dp2-fused/)

### 共用注意力分數、迴圈排程與梯度布局

把因果區塊的 BF16 機率和分數梯度寫入暫存，讓 dQ、dK/dV 共用。32／48 列共需 **816／1,224 MiB** 暫存。含前處理的反向由 **2.33／3.52 ms** 增到 **4.09／6.11 ms**，梯度相對 L2 差低於 `1.8e-5`。保留逐核重算。另將現行 dK/dV 的雙層迴圈平坦化並調整 pipeline，所有有效配置的 dK 和 dV 均逐位元相同。最快配置在 32／48 列分別為 **1.49／2.20 ms**，現行為 **1.46／2.22 ms**。[共用分數及排程數據](../results/diamondhill-perf/rocm/parity-shared-attention-scores/) · [共用分數探針](../results/diamondhill-perf/shared_scores_attention_probe.py)

另以分頭 batched GEMM 直接將上游梯度寫成 head-major。含該投影和注意力反向，32／48 列由 **2.65／3.98 ms** 增到 **3.27／4.92 ms**。單純調整同一份上游梯度的布局，三項注意力梯度仍逐位元一致，48 列反向由 3.50 到 3.53 ms，單獨做轉排後為 3.68 ms。[上游梯度布局](../results/diamondhill-perf/rocm/parity-shared-attention-scores/upstream-layout.json)

### CK 權重預排

直接編譯 gfx90a 的 CK B-preshuffle 路徑，按每次更新重排一次權重、11 個微批共用來攤提。48 列的八個前向及輸入梯度方向中，只有 Gate/Up 前向略快，從 **2.496 到 2.483 ms**，輸出有少量浮點差。補掃更寬的 FFN tiles 後，32 列 Gate/Up 輸入梯度及 Down 前向分別快 **1.26%／0.45%**，後者逐位元相同。各採用候選都通過抽樣 FP32 對照，正式入口維持原調優表。[原始算子結果及重跑命令](../results/diamondhill-perf/rocm/parity-ck-preshuffle/) · [CK 權重預排說明](https://github.com/ROCm/composable_kernel/blob/develop/example/ck_tile/03_gemm/README.md)

### 40 列微批

替 40 列補齊 12 個投影 GEMM 方向的 TunableOp 表。初次掃描達時限時留下 11 組結果，再載入既有紀錄完成 Down 權重梯度。40 列的 Wave64 注意力反向由 **4.45 降到 3.02 ms**，相對 AOTriton 的三項梯度逐位元相同。[40 列算子讀數](../results/diamondhill-perf/rocm/parity-uncovered-microbatch/attention40.json)

HIP 0 的八步配對固定每步 524,288 tokens、種子 379 與 8 列路由分組。40 列為 **43,432 tokens/s／41.23 GiB**，48 列為 **44,141 tokens/s／47.98 GiB**。40 列省 **6.75 GiB**、吞吐低 **1.61%**。微批差異改變了梯度累積的加總順序，首步抽樣梯度相對 L2 差 0.083%，深、淺留出 BPB 變動 −0.0109、−0.0139。速度主配方維持 48＋32 列。[整步配對摘要](../results/diamondhill-perf/rocm/parity-uncovered-microbatch/summary.json)

### 單次讀取的 BF16 詞表交叉熵

在 HIP 6 將每對 BF16 logits 打包進一個 32 位元暫存器，整列完成最大值與指數和歸約後直接寫回梯度。固定詞表 50,257、實體列距 50,304，以 BF16 logits 比對編譯交叉熵的完整前反向。256 執行緒配快速指數時，8,192／16,384 列為 **1.53／3.02 ms**，編譯版本為 **4.16／8.28 ms**。16,384 列的逐 token loss 最大差 `1.91e-6`，823,410,688 個 BF16 梯度中有 99,870 個位元模式不同，抽樣相對 L2 差 `3.15e-6`。測試涵蓋忽略標籤與詞表兩端，原地覆寫的 loss 和梯度也與分開緩衝區逐位元一致。[算子讀數](../results/diamondhill-perf/rocm/parity-packed-vocab-ce/operators.json) · [HIP 原始碼](../results/diamondhill-perf/packed_vocab_ce.hip) · [HIP 指數函式](https://rocm.docs.amd.com/projects/HIP/en/docs-7.2.0/reference/math_api.html)

在同一 GCD 固定 seed 379、每步 524,288 個 FineWeb tokens、48＋32 列微批、8 列路由分組及 16,384 列詞表塊。八步配對的暖機後五步為 **44,619 → 45,761 tokens/s（+2.56%）**，峰值配置 **47.98 → 48.32 GiB**。首步抽樣梯度相對 L2 差 **0.075%**，完整梯度、更新後權重和 AdamW 動量有差異。八步內的深路訓練 CE 最大相差 **0.437 nats**，末步留出深／淺 BPB 改變 **−0.00148／−0.00125**。此配方由基準探針選用，留出評估沿用編譯詞表。[同卡配對及數值核對](../results/diamondhill-perf/rocm/parity-packed-vocab-ce/summary.json) · [重跑命令](../results/diamondhill-perf/rocm/parity-packed-vocab-ce/reproduce.sh)

以同一套獨立 GEMM 和緩衝區，改回原本的線上正規化與精確梯度計算，取後五步為 **44,498 tokens/s**。首步完整更新、八步訓練指標與末步留出集均與編譯基準逐位元一致，隔離了新核心的速度與數值效應。[拆分對照](../results/diamondhill-perf/rocm/parity-packed-vocab-ce/online-379-6-8/)

同樣的訓練配方各跑 32 步、取後 24 步，兩個種子在各自 GCD 以相反順序執行兩個核心。兩對的末步留出深淺 BPB 都升高，速度讀數列為近似核心的實驗結果。正式配方採用編譯詞表。[32 步配對與稽核](../results/diamondhill-perf/rocm/parity-packed-vocab-ce/summary.json)

| 種子／HIP GCD | 編譯基準 tokens/s | 單次讀取 tokens/s | 末步留出深／淺 BPB 變化 |
| --- | ---: | ---: | ---: |
| 211／2 | 44,565 | 45,920 | +0.01511／+0.02135 |
| 379／6 | 44,443 | 45,756 | +0.01319／+0.01212 |

用另一顆 GCD 跑八步，將單次讀取核心和下一塊詞表投影放在兩條串流。串行 **45,532 tokens/s**，重疊 **45,250 tokens/s**，峰值配置 **48.32 → 49.86 GiB**。兩個排程的首步完整更新、八步訓練指標及留出集相同。[重疊對照](../results/diamondhill-perf/rocm/parity-packed-vocab-ce/summary.json)

### RMSNorm 反向流水級數

以 DiamondHill 的已編譯訓練核心，重播每次 32 列的 FP32 權重梯度部分和。每個形狀掃 21 組工作群組和流水級數，在輸入梯度、FP32 部分和及其歸約結果與預設逐元素相等的配置中選最快值。[算子及數值核對](../results/diamondhill-perf/rocm/parity-rmsnorm-schedule/operators.json) · [重跑命令](../results/diamondhill-perf/rocm/parity-rmsnorm-schedule/reproduce.sh)

| token 列數 | 梯度輸入 | 預設 | 相等配置最快 |
| ---: | --- | ---: | ---: |
| 32,768 | 殘差與單一投影 | 218.94 µs | 211.36 µs |
| 32,768 | 殘差與兩個投影 | 282.06 µs | 272.76 µs |
| 49,152 | 殘差與單一投影 | 309.96 µs | 303.14 µs |
| 49,152 | 殘差與兩個投影 | 422.68 µs | 404.62 µs |

較快且相等的配置維持每次處理一列和兩個 wave，流水級數從一增加到二或三。以正式批量時間線的呼叫次數加權，估計每步省約 **6 ms**，約佔單步 **0.06%**。較寬的四 wave 配置改變了輸入梯度。基準保留編譯器原選擇。[原始更新時間線](../results/diamondhill-perf/rocm/parity-aotriton-schedule/trace-serial-kv/budget.json) · [Inductor 排程實作](https://github.com/pytorch/pytorch/blob/main/torch/_inductor/runtime/triton_heuristics.py)

### 保留原數值的詞表梯度向量化

保留原線上正規化的逐列最大值與 log-sum，只替換梯度寫回。在 16,384 列，Triton 的梯度階段為 **4.46 ms**，HIP 以 128 位元分組讀寫為 **2.65 ms**。原 HIP `expf` 版本在約 8.23 億個梯度元素中改變 43,172 個數值，僅替換 OCML bitcode 或調整編譯器浮點收縮旗標得到同樣差異。重現已安裝 Triton 的指數範圍縮減指令順序後，逐 token loss 及所有梯度數值相同。含忽略標籤的測例在 8,192／16,384 列有 39／78 個零值符號差異。另用涵蓋 −128 至 128 的 logits、全為有效標籤的壓力測試，兩個形狀的 loss 和完整 BF16 梯度逐位元相等。[標準算子對照](../results/diamondhill-perf/rocm/parity-vocab-exact-vector/operators-triton-exp.json) · [極值算子對照](../results/diamondhill-perf/rocm/parity-vocab-exact-vector/operators-triton-exp-stress.json) · [重跑命令](../results/diamondhill-perf/rocm/parity-vocab-exact-vector/reproduce.sh)

同一 HIP 6 的 FineWeb seed 379 八步配對為 **44,619 → 45,076 tokens/s（+1.02%）**，取後五步。首步完整梯度、更新前後權重和 AdamW 動量逐位元相同，八步訓練指標、末步留出 BPB 和路由比例均相同。各自的 32 步配對取後 24 步，211 為 **44,565 → 45,004**，379 為 **44,443 → 44,822 tokens/s**。211 的 32 步訓練記錄及四次留出評估均相同。379 的訓練記錄相等至第 31 步，前三次留出評估相同，末步深／淺 BPB 差 **−1.75e-6／+2.35e-6**。[同卡數值及整步讀數](../results/diamondhill-perf/rocm/parity-packed-vocab-ce/summary.json)

### 向量化詞表正規化與訓練入口

把一整列 logits 留在暫存器的融合探針，在 16,384 列約需 **24 ms**，編譯報告為 198 個 VGPR 與 118 個 SGPR spill。獨立正規化每次讀取連續四個 BF16 logits，沿用原本 2,048 欄的線上更新，重現每個 lane 的累加順序。16,384 列的正規化由 **4.12 降至 2.88 ms**，搭配向量化梯度共 **5.54 ms**，原編譯交叉熵前反向為 **8.29 ms**。兩種列數、一般及 −128 至 128 極值資料、六種實際訓練梯度係數的完整 loss 與 BF16 梯度都逐位元對齊。[一般及極值基準](../results/diamondhill-perf/rocm/parity-vocab-fused-exact/operators.json) · [梯度係數核對](../results/diamondhill-perf/rocm/parity-vocab-fused-exact/scales.json) · [Triton 布局](https://triton-lang.org/main/getting-started/tutorials/gluon/layouts.html)

原生訓練以 `--packed-vocab-library PATH` 選用向量化正規化與梯度，搭配 `--stream-vocab-head --compile-head --head-chunk 16384`。庫使用訓練 ABI 1，限定於 gfx90a 的 50,257 詞表，留出集使用編譯交叉熵。DP2 每步 131,072 tokens、每 rank 48＋16 列的四步驗證中，三個計時步為 **76,889 → 78,048 tokens/s（+1.51%）**，兩個 rank 及配置間的首步完整梯度、更新前後權重和 AdamW 動量相等，四步訓練指標及末步留出評估也相同。[原生旗標](../native_reader_web_train.py) · [建置及算子驗證](../results/diamondhill-perf/rocm/parity-vocab-fused-exact/reproduce.sh) · [訓練配對](../results/diamondhill-perf/rocm/parity-vocab-fused-exact/summary.json)

HIP 6 的單 GCD 配對固定每步 524,288 tokens，取八步中的後五步，由 **44,639 升到 45,386 tokens/s（+1.67%）**。首步完整梯度、更新前後權重和 AdamW 動量逐位元相同，八步訓練記錄和末步留出集結果相等。峰值配置顯存為 **47.98 → 48.32 GiB**。同模型、同種子與同資料的既有 4090 參照為 49,534 tokens/s，這次單 GCD 短測達 **91.6%**。[單卡與 DP2 驗證](../results/diamondhill-perf/rocm/parity-vocab-fused-exact/summary.json) · [重跑命令](../results/diamondhill-perf/rocm/parity-vocab-fused-exact/replay-native.sh)

正式入口的兩組 32 步複驗取後 24 步。211 為 **44,565 → 45,313 tokens/s（+1.68%）**，379 為 **44,443 → 45,007 tokens/s（+1.27%）**。兩組的首步完整更新雜湊相同。211 的訓練記錄與留出集均相等，379 的末步深／淺 BPB 差 **−1.75e-6／+2.35e-6**，錄得最大路由 BCE 差 **1.90e-5 nats**。同種子與同訓練資料的 379 長測是 4090 的 **90.9%**。[兩組長測及稽核](../results/diamondhill-perf/rocm/parity-vocab-fused-exact/summary.json) · [重跑命令](../results/diamondhill-perf/rocm/parity-vocab-fused-exact/replay-native.sh)

### SwiGLU 係數查表

把 65,536 種 BF16 gate 位元模式的 SiLU 與兩項導數係數預先算成 FP32。一般輸入、覆蓋全部編碼的測例，以及兩種表布局的 forward 和 backward 都與現行核心逐位元一致。前反向合計在 32,768 列為 **0.899 → 1.254 ms**，49,152 列為 **1.341 → 1.871 ms**。查表候選都較慢，正式入口沿用現行 Wave64 核心。[完整算子讀數](../results/diamondhill-perf/rocm/parity-swiglu-lut/operators.json) · [重跑命令](../results/diamondhill-perf/rocm/parity-swiglu-lut/reproduce.sh)

## DP4 分片權重直接回收與 DP2 統計歸約

在 HIP 2–5，以 seed 379、每步 524,288 個 FineWeb tokens、每 rank 48＋48＋32 列、原生詞表核心，讓分片 AdamW 的 `all-gather` 直接寫入綁定詞表權重。其餘權重桶的回收後複製在另一條 stream 上等待各自通訊，再與剩餘更新重疊。第三步四個 rank 的完整裁切後梯度、更新前後參數與 AdamW 動量均與原分片排程逐位元相同，八步訓練記錄及留出集也都相同。[分片程式](../results/diamondhill-perf/sharded_adam_probe.py) · [數值稽核](../results/diamondhill-perf/rocm/parity-dp4-direct-weight-gathers/summary.json)

同程序交錯比較，去除暖機後每種排程各量八步。原分片回收為 **164,461 tokens/s**，直接回收為 **164,103 tokens/s（−0.22%）**，實測四個四步區塊的步時差為 **−25.03／+0.24／−2.83／−0.14 ms**，正值代表直接回收較快。兩次獨立預設 DDP 為 **163,921／163,860 tokens/s**，每組各 16 個計時步。兩類分片與預設 DDP 的歸約加總順序及裁切分組不同，第三步完整更新雜湊有所差異。正式吞吐配方採預設 FP32 DDP。[整步讀數](../results/diamondhill-perf/rocm/parity-dp4-direct-weight-gathers/summary.json) · [重跑命令](../results/diamondhill-perf/rocm/parity-dp4-direct-weight-gathers/reproduce.sh)

另各追蹤一次第 5 步，四個 rank 的權重複製由 **31 降到 29 次**，核心區間合計由 **3.27–3.43 降至 2.52–2.73 ms**。其中與其他更新或通訊核心重疊的時間也從 **0.86–1.09 降至 0.19–0.55 ms**。AdamW 與權重回收的整段 GPU 時間維持在 **25.44–25.63／25.52–25.69 ms**。吞吐以上一段未開啟追蹤的結果為準。[原分片時間線](../results/diamondhill-perf/rocm/parity-dp4-direct-weight-gathers/trace-overlap/overlap.json) · [直接回收時間線](../results/diamondhill-perf/rocm/parity-dp4-direct-weight-gathers/trace-overlap-direct/overlap.json)

另在 HIP 0、1 將每步日誌的三個 FP32 loss 統計提早做非同步 all-reduce，與梯度裁切及 AdamW 重疊。每步 131,072 tokens、每 rank 微批 32，兩組首尾預設與候選取後 20 步。含日誌和留出評估的牆鐘吞吐為 **72,208／72,050** 與 **71,532 tokens/s**。第 3 步的四項完整更新雜湊、24 步訓練和留出集完全相同。提早統計歸約留在探針旗標，普通入口使用原排程。[數值稽核與吞吐](../results/diamondhill-perf/rocm/parity-dp4-direct-weight-gathers/summary.json) · [重跑命令](../results/diamondhill-perf/rocm/parity-dp4-direct-weight-gathers/metrics.sh)

## 注意力反向的預取、MFMA 布局和 LLVM 排程

以 HIP 2 的 32 列及 HIP 0 的 48 列重播正式 BF16、12Q／3KV、長度 1024、頭寬 64 的反向算子。使用 AOTriton 前向的 LSE 和正式的 delta 準備核心，逐位元比對完整梯度。計時的基準在每類掃描前後各量一次。表內候選均通過逐位元比對。[完整讀數與編譯器版本](../results/diamondhill-perf/rocm/parity-kv-prefetch/summary.json) · [重跑命令](../results/diamondhill-perf/rocm/parity-kv-prefetch/reproduce.sh)

| 算子與排程 | 32 列基準 → 候選 | 48 列基準 → 候選 |
| --- | ---: | ---: |
| dK/dV，手動預取下一個 Q 或上游梯度 tile | 1.434 → 1.448 ms | 2.216 → 2.275 ms |
| dK/dV，Gluon MFMA 布局及最快的顯式 buffer load | 1.455 → 1.544 ms | 2.221 → 2.319 ms |
| dK/dV，正式核心加 LLVM 指令排程提示 | 1.444 → 1.461 ms | 2.221 → 2.258 ms |
| 含 RoPE 的 dQ，正式核心加 LLVM 指令排程提示 | 0.791 → 0.783 ms | 1.184 → 1.167 ms |

預取全部候選都保留了原 FP32 加總順序，雙輸入預取的主要配置額外出現 21 個暫存器溢出。48 列最佳 Gluon 候選把 LDS 配置從 **8 降至 4 KiB**，耗時增加 **4.4%**。LLVM 提示的 dQ 局部改善為 0.99%／1.45%，以既有完整更新時間線的 429 次呼叫估算，每步最多約 7.5 ms，約 0.06%，這一項是算子估算。正式訓練使用已驗證的 Wave64 反向。[基準時間線](../results/diamondhill-perf/rocm/parity-aotriton-schedule/trace-serial-kv/budget.json) · [MFMA 布局](https://triton-lang.org/main/gluon/api/generated/triton.experimental.gluon.language.amd.AMDMFMALayout.html)

兩級及三級流水線另分別在 Triton 的非同步複製選項開啟與關閉下重播。32 列 dK/dV 的候選均有位元差異，48 列通過的候選仍慢約 1%–2%。強制非同步複製後，兩個列數的 dQ 都在 `ttg.async_copy_global_to_local` 降階失敗。腳本逐項記錄編譯失敗和梯度差異。[兩個列數的流水線結果](../results/diamondhill-perf/rocm/parity-kv-prefetch/summary.json)

## 詞表 GEMM 布局與前向分塊

原時間線的詞表前向、輸入梯度與權重梯度分別約 **720、587、596 ms／更新**。以 50,257 個詞、BF16 和 16,384 tokens 重播，實體列距 50,304 的三個 GEMM 合計 **30.36 ms**。掃其餘九個列距，預設 BLAS 的最快合計 **30.33 ms**，同一輸入的三份結果皆逐位元一致。補零到物理寬度後最快 **30.34 ms**，輸入梯度出現 240 個 BF16 位元差異。把詞表尾端拆為獨立小 GEMM，50,240／17 的切分在前向／權重梯度分別有 38／11 個位元差異。這是固定張量的算子測量。[布局及切分讀數](../results/diamondhill-perf/rocm/parity-vocab-layout-scan/summary.json) · [重跑命令](../results/diamondhill-perf/rocm/parity-vocab-layout-scan/reproduce.sh)

用同一批輸入量 32,768 與 49,152 tokens。大型前向 GEMM 的完整 BF16 輸出與 16,384-token 分塊相等。放大輸入梯度的 GEMM 時，每個原分塊約有 7,000 個位元差異。放大權重梯度 GEMM 時，與原分塊 BF16 後再以 FP32 求和的參照相比，相對 L2 差為 **0.23%**。[單項梯度數值](../results/diamondhill-perf/rocm/parity-vocab-layout-scan/chunk-numerics-hip2/operators.json)

在正式 524,288 tokens／更新的 FineWeb 模型中，各配置跑八步、取後五步，留出集維持原 16,384-token 分塊。只放大投影及交叉熵，讓 dX、dW 保持原分塊與加總順序，兩個種子首步完整梯度、權重與 AdamW 動量、八步訓練讀數和留出集皆逐位元一致。[同卡配對與完整稽核](../results/diamondhill-perf/rocm/parity-vocab-layout-scan/summary.json)

| 改動 | 種子／HIP | 基準 → 候選 tokens/s | 首步抽樣梯度相對 L2 差 |
| --- | --- | ---: | ---: |
| 前向、dX 採 32,768，dW 仍為 16,384 | 211／4 | 44,968 → 45,218 | 0.0722% |
| 三個 GEMM 採 32,768 | 379／6 | 45,236 → 45,403 | 0.0622% |
| 僅前向及交叉熵採 49,152 | 211／4 | 44,968 → 45,157 | 0 |
| 僅前向及交叉熵採 49,152 | 379／6 | 45,236 → 45,391 | 0 |

49,152-token 前向的峰值配置為 **48.32 → 51.39 GiB**。已接上可選的 `--packed-vocab-forward-chunk 49152`，搭配 `--head-chunk 16384`。該值記入執行設計，留出集和非 packed 的回退路徑仍使用原 `--head-chunk`。原生入口的兩組 32 步同卡對照以相反順序執行。[訓練入口](../native_reader_web_train.py) · [原生長測命令](../results/diamondhill-perf/rocm/parity-vocab-layout-scan/verify-native.sh)

在同一 HIP 0 另重播 27 個實際 GEMM 形狀。ROCm 10.2 只在測試程序載入其 GEMM 程式庫和相依 runtime，確認 rocBLAS 與 hipBLASLt 都由隔離目錄載入。舊版預設與新版預設的 24 個投影合計 **23.300／23.302 ms**，三個詞表方向合計 **30.760／30.855 ms**。兩邊 27 個輸出的抽樣雜湊一致。現行版本的調優投影合計 **21.821 ms**。各方向計時各取一次再相加，這些總和沒有按訓練呼叫次數加權。[版本及算子讀數](../results/diamondhill-perf/rocm/parity-vocab-layout-scan/summary.json) · [隔離重跑命令](../results/diamondhill-perf/rocm/parity-vocab-layout-scan/versions.sh) · [AMD 10.2 套件](https://rocm.docs.amd.com/en/docs-10.2.0/install/rocm.html)

### 原生長測與詞表梯度累加

49,152-token 前向的兩組 32 步對照均完成。211 的 **45,383 → 45,358 tokens/s（−0.06%）**，379 的 **45,209 → 45,275 tokens/s（+0.15%）**。兩對首步完整梯度、權重、AdamW 動量雜湊相同，32 步的訓練記錄與四次留出集均相同。放大前向仍需額外約 3.07 GiB，在這兩組的整步吞吐效果接近零，普通配置採用 16,384-token 分塊。期間兩個訓練 GCD 的 12 次 AMD SMI 抽樣均為 GFX 1,700 MHz、HBM 1,600 MHz，狀態為 `UNTHROTTLED`。[32 步稽核](../results/diamondhill-perf/rocm/parity-vocab-layout-scan/summary.json) · [硬體讀數](../results/diamondhill-perf/rocm/parity-vocab-layout-scan/native32-clock-samples.json)

詞表每塊的 GEMM 保留 BF16 寫回，之後直接加到原有 FP32 累積張量，讓 ATen 在加法內轉成 FP32。第一塊仍直接轉成 FP32。以完整 50,257 × 768 梯度反覆計算，分離轉型與加總為 **560 µs**，ATen 混合型別加總為 **350 µs**，Triton 最快候選為 **302 µs**。三種皆與同一順序的 FP32 加總逐位元一致。每完整雙路徑更新有 53 次加總。按算子讀數估計 ATen 每步約省 11 ms。種子 211 同卡八步為 **44,968 → 45,008 tokens/s**，峰值配置顯存 **48.32 → 48.11 GiB**，首步完整狀態、八步訓練記錄和留出集相同。原生路徑採用 ATen 寫法。[累加算子](../results/diamondhill-perf/rocm/parity-vocab-layout-scan/accumulation-hip4/operators.json) · [訓練稽核](../results/diamondhill-perf/rocm/parity-vocab-layout-scan/summary.json) · [更新程式](../native_reader_web_vocab.py)

同卡以原生入口複驗也是逐位元一致，吞吐為 **45,127 tokens/s**，峰值配置 **48.11 GiB**。八步對照的改善在 **0.09%–0.35%**。211／379 的同卡 32 步讀數分別為 **45,383 → 45,389** 及 **45,209 → 45,059 tokens/s**，配置顯存均省 **0.21 GiB**。兩組首步完整更新及所有訓練與留出讀數均相同。[原生測速及稽核](../results/diamondhill-perf/rocm/parity-vocab-layout-scan/summary.json) · [原生重跑命令](../results/diamondhill-perf/rocm/parity-vocab-layout-scan/verify-native.sh)

### ROCm 10.2 重新調優及同卡投影重播

針對隔離的 rocBLAS 5.8 及相應 hipBLASLt 重建 24 個投影形狀的調優表，按版本驗證欄合併後在 HIP 2 與現行表重播。依 10 個 48 列微批、1 個 32 列尾批的投影呼叫數估算，投影累計時間為 **5,794 → 5,776 ms／更新**，約省 **19 ms**。這是算子計時推算，24 個形狀有 20 個輸出抽樣雜湊相同。最快的差異來自 48 列 Query／Out 權重梯度，該形狀的輸出抽樣有位元差異。普通訓練採用現行調優表。[按呼叫數加權的讀數](../results/diamondhill-perf/rocm/parity-vocab-layout-scan/summary.json) · [新表](../results/diamondhill-perf/rocm/parity-vocab-layout-scan/rocm102-retuned-projections.csv) · [隔離重跑命令](../results/diamondhill-perf/rocm/parity-vocab-layout-scan/versions.sh)

## DP2／DP4 梯度打包及裁切重疊

36 層雙路徑配方採用新版詞表梯度累加，每 rank 固定 48＋48＋32 列，DP2／DP4 各更新 262,144／524,288 tokens。每個拓撲內使用同一份初始化與 FineWeb 資料，核對第 3 步每個 rank 的完整裁切後梯度、更新前後權重和 AdamW 動量，並記錄 12 步訓練與終點留出集。首尾預設和兩個通訊候選均逐位元一致。時間取前四步之後的八個更新，留出評估另計。DP2 在同一封裝的 HIP 4、5，DP4 在兩個封裝的 HIP 2、3、6、7。[整步讀數與稽核](../results/diamondhill-perf/rocm/parity-ddp-bucket-packing/summary.json) · [重跑命令](../results/diamondhill-perf/rocm/parity-ddp-bucket-packing/reproduce.sh)

| 配方 | DP2 tokens/s | DP4 tokens/s |
| --- | ---: | ---: |
| 預設 FP32 DDP，首尾各一輪 | 83,266／82,758 | 162,628／160,435 |
| 批次複製梯度桶 | 83,193 | 161,160 |
| 歸約後立即計算各張量 L2 範數 | 82,293 | 161,729 |
| 批次複製並重用梯度桶視圖 | 82,545 | — |

提早計算範數的版本在每個桶的 FP32 all-reduce 完成後直接計算各參數的 L2 範數，最後按原有參數順序合成全域範數並統一裁切。DP4 兩個候選皆在首尾複測範圍內。DP2 重用梯度桶視圖把峰值配置顯存由 **48.11 降至 47.13 GiB／GCD**，吞吐比兩輪預設均值低 **0.56%**。正式訓練選用預設 FP32 DDP。[實驗 hook](../results/diamondhill-perf/ddp_probe.py) · [PyTorch DDP](https://docs.pytorch.org/docs/stable/generated/torch.nn.parallel.DistributedDataParallel.html)

同一封裝的 HIP 0、1 另做同輸入診斷。每個 rank 都讀取 rank 0 的訓練列，讓各 rank 在相同初始化下產生相同梯度。預設首尾為 **80,938／81,102 tokens/s**，停用梯度桶歸約為 **81,117 tokens/s**，相差約 **0.12%**（對首尾均值）。第三步完整狀態、12 步訓練和終點留出集逐位元一致。這些 tokens/s 計的是裝置處理量，包含跨 rank 重複的資料。此測試估計這個同封裝、同輸入負載的通訊成本，正式訓練以各 rank 讀取不同資料。[診斷讀數及稽核](../results/diamondhill-perf/rocm/parity-ddp-bucket-packing/summary.json)

第 6 步的 DP2 時間線顯示，提早排程將 **1.34–1.44 ms** 的範數核心移入計算期間，但範數核心總時間由 **1.69–1.70 增至 2.40–2.49 ms**。從最後一個 rank 加完綁定詞表梯度算起，歸約尾端由 **2.79 降至 2.58 ms**。DP4 的一次預設追蹤中，四個 rank 加完本地詞表梯度的時間相差 **61.4 ms**，最後一個 rank 就緒後尚需 **8.99 ms** 完成歸約，約佔該步 **0.28%**。各時間線各抽一個更新，吞吐比較以獨立的八步計時為準。[DP2 時間線](../results/diamondhill-perf/rocm/parity-ddp-bucket-packing/dp2-trace-clip/overlap.json) · [DP4 時間線](../results/diamondhill-perf/rocm/parity-ddp-bucket-packing/dp4-trace-control/overlap.json) · [剖析程式](../results/diamondhill-perf/ddp_overlap_trace.py)

## DP4 的 GCD 就緒差與封裝配置

同一批量逐步追蹤第 5–7 步。預設順序的就緒差為 **63.2、63.2、102.1 ms**，反轉 rank 對應後為 **52.1、54.0、51.7 ms**。在這六步，AMD SMI 的裝置 **0** 都最早完成梯度，裝置 **5** 都最晚完成。第一個微批的前向 GPU 核心累計時間，裝置 0 為 **530.18–531.19 ms**，裝置 5 為 **541.01–543.42 ms**。最晚的 rank 就緒後再等 **8.18–9.31 ms** 完成歸約。rank 與硬體的對應由 HIP UUID 和 KFD topology 裝置 ID 查證。反轉時第三步的完整梯度和 AdamW 動量雜湊有差異，抽樣梯度相同，三項終點留出 BPB 最大絕對差為 **3.63e-6**。[逐步時間線、裝置對應與數值核對](../results/diamondhill-perf/rocm/parity-dp4-rank-readiness/summary.json)

`torchrun --numa-binding exclusive` 實際把每 rank 的可用 CPU 由 128 個縮至 64 個。就緒差為 **91.6、60.7、60.4 ms**，和預設順序範圍交疊。第三步完整梯度、權重及動量與預設逐位元一致。雙 GCD 共用封裝的計時段中，AMD SMI 抽樣讀到接近 **560 W** 設定上限的封裝功耗和低於 1,700 MHz 的 GFX 時脈。[綁核追蹤](../results/diamondhill-perf/rocm/parity-dp4-rank-readiness/trace-exclusive/overlap.json) · [功耗及溫度上限](../results/diamondhill-perf/rocm/parity-dp4-rank-readiness/limits.json)

以兩封裝、四封裝、四封裝、兩封裝的順序量測同一份 FineWeb 訓練。四組均為 DP4、每步 524,288 tokens、每 rank 48＋48＋32 列、seed 379、BF16 計算及預設 FP32 all-reduce。每輪 16 步，四步暖機後量 12 步。[可重跑命令](../results/diamondhill-perf/rocm/parity-dp4-rank-readiness/reproduce.sh) · [完整對照](../results/diamondhill-perf/rocm/parity-dp4-rank-readiness/summary.json)

| DP4 配置 | `ROCR_VISIBLE_DEVICES` | 兩次吞吐 | 各 GCD 時脈中位數 | 每封裝功耗範圍 |
| --- | --- | ---: | ---: | ---: |
| 兩個封裝各用兩個 GCD | `2,3,6,7` | 162.41k／162.38k tokens/s | 1,485–1,550 MHz | 518–559 W |
| 四個封裝各用一個 GCD | `0,2,4,6` | 176.96k／176.65k tokens/s | 1,700 MHz | 334–378 W |

四封裝平均快 **8.87%**。所有計時抽樣的最高 hotspot 都在 **78–79 °C**。每種拓撲的兩次執行各自逐位元複現首步狀態及所有訓練與留出讀數。跨拓撲首步初始權重相同，梯度抽樣的相對 L2 差 **5.90e-10**。RCCL 加總順序的差異隨更新累積，動態深路 CE 的最大逐步差 **0.2215 nats**，16 步終點深／淺留出 BPB 差 **−0.00451／−0.00399**。精確複現時需記錄 GCD 拓撲和 rank 順序。[首步及曲線稽核](../results/diamondhill-perf/rocm/parity-dp4-rank-readiness/summary.json)

另外把 FP32 梯度先 all-gather 成固定 rank 順序，再於各裝置本地平均。此探針的兩封裝／四封裝吞吐為 **159.44k／175.76k tokens/s**，分別比各自預設的兩輪均值低 **1.82%／0.59%**，峰值配置顯存增加約 **1.24 GiB／GCD**。兩種拓撲的首步完整梯度、更新前後權重、AdamW 動量及 16 步終點留出 BPB 逐位元一致。各步記錄的深／淺 CE 最大差 **9.54e-7 nats**，梯度範數完全一致。本次完整權重與動量雜湊取自首步。[固定順序探針](../results/diamondhill-perf/ddp_probe.py) · [數值與速度對照](../results/diamondhill-perf/rocm/parity-dp4-rank-readiness/summary.json)

### 單 GCD 資料搬移

把每個微批的同步搬移合成一次 pinned host buffer 非同步傳輸，保留每個微批的資料順序及 tensor 形狀。兩個種子在各自的同一 GCD 上以相反順序執行八步。211 為 **45,081 → 45,005 tokens/s（−0.17%）**，379 為 **44,924 → 45,202 tokens/s（+0.62%）**。兩對首步完整更新、八步訓練及留出集完全一致。實作保留在可重跑的探針 patch。[短測紀錄](../results/diamondhill-perf/rocm/parity-step-input-staging/) · [搬移探針](../results/diamondhill-perf/rocm/parity-step-input-staging/step-input-staging.patch)

## 單 GCD Writer 梯度寫回與 GEMM 時間

把私有 Writer 的 Key RoPE pullback 接到 dK/dV 寫回，保留旋轉前的 BF16 捨入，直接寫進原 KV 投影的連續梯度。共用 Reader KV 仍沿用獨立的梯度累積。32／48 列的完整算子反向為 **2.475 → 2.377 ms／3.721 → 3.572 ms**，dQ 與打包後的 KV 梯度逐位元一致。訓練時間線確認每步少 **198 個**旋轉與重排核心，對照中合計 **29.35 ms**。兩份追蹤各取一個更新，使用不同 GCD 核對分派。[算子讀數](../results/diamondhill-perf/rocm/parity-writer-kv-rope/operator-hip0.json) · [分派與訓練紀錄](../results/diamondhill-perf/rocm/parity-writer-kv-rope/)

各自在同一 GCD 以相反次序走八步，211 為 **45,408 → 45,446 tokens/s（+0.08%）**，379 為 **45,211 → 45,153（−0.13%）**。兩組的首步完整梯度、更新前後權重、AdamW 動量、八步訓練讀數與留出集完全相同。另測把詞表 dX GEMM 直接寫到目的切片，HIP 0 的 16,384 列算子為 **9.514 → 9.675 ms**，八步整體 **45,049 → 45,008（−0.09%）**，數值同樣逐位元一致。兩項改動均保留為可重跑探針。[整步讀數](../results/diamondhill-perf/rocm/parity-writer-kv-rope/summary.json) · [Key RoPE patch](../results/diamondhill-perf/rocm/parity-writer-kv-rope/writer-key-rope.patch) · [詞表 dX patch](../results/diamondhill-perf/rocm/parity-writer-kv-rope/head-gradient-destination.patch)

379 在 HIP 6 做 32 步相鄰長測，融合為 **45,329 tokens/s**，接著重跑預設為 **45,224（相差 +0.23%）**。較早同卡讀數是 **45,059**，以該次為對照的差距為 **+0.60%**。兩個預設與融合的首步完整狀態、32 步訓練讀數及四次留出評估都逐位元一致。這次相鄰配對只涵蓋一個種子，短測的差距跨越正負。[兩份長測對照](../results/diamondhill-perf/rocm/parity-writer-kv-rope/summary.json)

將 Q 與 KV 權重合成單次 Writer forward GEMM，49,152 列由 **724 → 741 µs**，dX／dW 合計由 **2.232 → 1.960 ms**。合併 dX 改變兩路 BF16 捨入與加總的邊界，這個測例的 FP32 dX 相對 L2 差約 **0.235%**，forward 與兩項 dW 也有位元差。這組只量算子。[合併投影讀數](../results/diamondhill-perf/rocm/parity-writer-kv-rope/writer-qkv-hip0.json)

保留各自的 dX 算式，只合併 Q、KV 權重梯度。32,768／49,152 列在 HIP 6／4 的首尾基準均值為 **542／775 µs**，各掃 48 個 hipBLASLt 解法後，最快的預打包 GEMM 為 **516／749 µs**。各複驗最快 12 個解法，完整 BF16 權重梯度皆有位元變動。把實際梯度打包列入，預設合併耗時為 **712／1,073 µs**。另把原兩個 dW 搬到副串流與 dX 重疊，四份梯度保持逐位元一致，32,768 列由 **1.032 增至 1.114 ms**，49,152 列由 **1.502 降至 1.480 ms**。兩種形狀都是固定合成輸入的算子重播。Writer 配方沿用各自的 GEMM。[32,768 列](../results/diamondhill-perf/rocm/parity-writer-kv-rope/qkv-weight-hip6.json) · [49,152 列](../results/diamondhill-perf/rocm/parity-writer-kv-rope/qkv-weight-hip4.json)

用同一份調優表逐一重播已知 GEMM 形狀，按核心符號和工作群組網格對回完整訓練步。**7.66 秒** GEMM 時間中，FFN Gate/Up 前反向合計 **2.92 秒**，FFN Down **1.48 秒**，詞表前向與兩項梯度 **1.90 秒**。未對應到已重播形狀的 GEMM 約 **9.9 ms**，少數共用符號和網格的形狀在表上列為合計。[逐形狀時間](../results/diamondhill-perf/rocm/parity-writer-kv-rope/gemm-attribution.json) · [重播及歸類程式](../results/diamondhill-perf/writer_gemm_trace.py)

再於空閒的 RTX 4090 GPU 0 和 DiamondHill HIP 4 單測 BF16 投影。49,152 列、同一矩陣形狀的 Gate/Up 前向是 **1.918／2.510 ms**（4090／MI250），輸入梯度是 **1.919／2.320 ms**，權重梯度是 **2.100／2.318 ms**。按各平台的正式微批和每次更新的投影呼叫數外推，MI250 的 Gate/Up＋Down 約 **4.49 秒**，4090 約 **3.88 秒**，相差約 **0.60 秒**。另外重播 16,384 列的詞表 GEMM，4090 用密集詞表列、MI250 用已調優的 padded 列距，按 64 次呼叫外推是 **1.90／1.96 秒**。這些是獨立算子外推，同模型訓練吞吐以完整更新為準。各算子都通過抽樣 FP32 參照。[4090 算子](../results/diamondhill-perf/rocm/parity-writer-kv-rope/projection-operators-4090.json) · [MI250 算子](../results/diamondhill-perf/rocm/parity-writer-kv-rope/projection-operators-hip4.json)

在現有 GEMM 分派下，49,152 列的 Gate/Up 前向改為直接寫出欄優先布局，從 **2.48 增至 3.45 ms**。另沿 token 列或輸出欄切成 2 或 4 個 GEMM，直接寫入原先的輸出張量。最快配置為 **2.78 ms**，同輪未分割為 **2.50 ms**。各分割配置和原來的完整 BF16 輸出都有位元差。[轉置讀數](../results/diamondhill-perf/rocm/parity-writer-kv-rope/ffn-output-layout-hip4.json) · [分割讀數](../results/diamondhill-perf/rocm/parity-writer-kv-rope/ffn-projection-split-hip4.json)

## gfx90a FFN 權重列距

保持矩陣的邏輯形狀、BF16 及原 rocBLAS 解法索引，只把 Gate/Up 和 Down 前向的權重實體列距加 64 個元素。49,152 個 tokens 的 Gate/Up 前向由 **2.482 降至 2.348 ms**，32,768 個 tokens 由 **1.716 降至 1.625 ms**。Down 的 49,152 列，原本首尾為 **1.197／1.230 ms**，加填充為 **1.171 ms**。完整算子輸出均逐位元相同。以新的列距重掃 rocBLAS 及 hipBLASLt，最快的 49,152 列 Gate/Up 配置仍是原解法。各形狀的原版與填充版均在同一 GCD 配對計時及做 FP32 抽樣核對。[列距掃描、同列距解法搜尋及重跑命令](../results/diamondhill-perf/rocm/parity-ffn-strides/)

以 HIP 0 分趟收集硬體計數，取每趟三次 dispatch 的中位數。49,152 列 Gate/Up 前向填充前後均執行 **37,748,736** 條 BF16 MFMA，L2 命中率 **86.54%／86.48%**，外部讀取計數差約 **0.08%**。`GRBM_GUI_ACTIVE` 由 **3.443 降至 3.238 百萬週期**。這組量測確認執行時間下降，外部流量和 MFMA 數量基本相同。[硬體計數](../results/diamondhill-perf/rocm/parity-ffn-strides/summary.json) · [ROCprofiler 計數方式](https://rocm.docs.amd.com/projects/rocprofiler-sdk/en/develop/how-to/using-rocprofv3.html)

八步訓練配對使用原形狀、原資料流與原反向 GEMM，納入每個微批的權重複製。211 為 **45,623 → 45,786 tokens/s（+0.36%）**，379 為 **44,995 → 45,302（+0.68%）**。兩對首步完整梯度、更新前後權重、AdamW 動量、訓練讀數和留出評估逐位元相同。測速均略過前三步。[整步配對](../results/diamondhill-perf/rocm/parity-ffn-strides/summary.json) · [訓練重跑命令](../results/diamondhill-perf/rocm/parity-ffn-strides/train.sh)

379 的 32 步配對取後 24 步，在同一 HIP 6 為 **45,224 → 45,423 tokens/s（+0.44%）**。兩次執行使用相同模型、種子、資料順序與 WSD，基準先量。首步完整更新、32 步訓練讀數及四次留出評估皆逐位元一致。與同模型及資料的 RTX 4090 **49,534 tokens/s** 比較，為 **91.7%**。[同卡長測與數值稽核](../results/diamondhill-perf/rocm/parity-ffn-strides/summary.json)

原生入口以 `--wave64-padded-ffn` 啟用。它套在 32／48 列、1,024 上下文的 FFN 訓練前向，搭配 `--compile-projections` 和帶填充簽章的調優表。正式入口八步驗證，HIP 0 單 GCD 為 **45,191 → 45,278 tokens/s（+0.19%）**，跨封裝 HIP 2、4 的 DP2 為 **88,156 → 88,887（+0.83%）**。DP2 每步 262,144 tokens，兩個 rank 及兩個配置間的首步完整更新一致。兩次驗證的訓練曲線和終點留出評估均逐位元一致。增加的峰值配置顯存約 **2.4 MiB／GCD**。[訓練入口](../native_reader_web_train.py) · [權重列距實作](../native_reader_wave64_ffn.py) · [調優表生成](../results/diamondhill-perf/rocm/parity-ffn-strides/padded_table.py) · [實測資料和範例調優表](../results/diamondhill-perf/rocm/parity-ffn-strides/)

### 四封裝 DP4 重疊複測

每步 524,288 tokens、seed 379、四個封裝各一顆 GCD，使用上述填充 FFN 與 FP32 All-reduce。標準重疊首尾為 **177.42k／178.53k tokens/s**，待所有桶就緒才歸約為 **175.69k tokens/s**。每次 12 步，取暖機後、排除完整狀態稽核的七步。各次標準與延後配方的第 5 步完整更新、12 步訓練記錄和終點留出集一致。將 CTA 上限設為 4 時是 **177.18k tokens/s**，梯度加總順序也有變化。設定 DDA 門檻的一輪記錄到一般 RCCL 通道，該輪的吞吐波動未歸因於 DDA。[對照、狀態稽核與選路日誌](../results/diamondhill-perf/rocm/parity-dp4-vocab-overlap/) · [RCCL DDA 門檻](https://rocm.docs.amd.com/projects/rccl/en/develop/api-reference/env-variables.html#algorithm-dispatch-and-tuning-gfx1250-mi450)

另把綁定詞表梯度分成兩組。最後一個微批從詞表讀取的 token 不會修改其餘列的輸入嵌入梯度，因此這些列可以在反向開始前啟動 All-reduce。驗證步共 **33,590／50,257** 列提前就緒，其本地梯度與完整反向逐位元一致。兩段歸約與原本單次歸約的全詞表相對 L2 差為 **8.68e-9**。同一分段算法提前或延後執行的完整更新雜湊一致。兩個八步測試各有四個計時步，未完成原定的交錯確認，數字留作診斷。正式訓練沿用原有 DDP。[分段探針](../results/diamondhill-perf/vocab_reduce_overlap_probe.py) · [短測與數值驗證](../results/diamondhill-perf/rocm/parity-dp4-vocab-overlap/summary.json)

### 單 GCD 的 FFN 權重預排

每次更新前一次性將 FFN 主權重轉為 BF16，準備密集反向權重及附列距的前向權重，再供十個 48 列微批及 32 列尾批共用。八步對照的吞吐變化為 **+0.49%／+0.17%**。379 的同 GCD、32 步對照取後 24 步，為 **45,423 → 45,494 tokens/s（+0.16%）**，達 RTX 4090 的 **91.84%**。第一步完整更新雜湊、逐步訓練指標和四次留出集讀數均一致。正式入口 `--wave64-stage-ffn-weights` 搭配 `--wave64-padded-ffn` 使用，211 八步複核為 **45,328 → 45,393 tokens/s**，峰值配置多約 **0.29 GiB**。在第一步後儲存並接續至第四步，模型、AdamW 和整條曲線與連跑一致。暫存權重不進 checkpoint。[整步對照](../results/diamondhill-perf/rocm/parity-ffn-update-pack/summary.json) · [訓練入口](../native_reader_web_train.py) · [續訓驗證](../results/diamondhill-perf/rocm/parity-ffn-update-pack/resume-native/verification.json)

把預排擴到注意力投影和詞表，379 八步測為 **45,616 → 45,753 tokens/s（+0.30%）**，完整更新和評估仍一致。另保留同一個 hipBLASLt 解法替 Gate/Up 權重梯度改列距。在 49,152 列的單項 GEMM，+96 列距重播為 **2.301 → 2.285 ms**。含 SwiGLU、輸入梯度及權重梯度的完整反向則約 **5.47 → 5.49 ms**。兩項梯度用不同 stream 時最快約 **5.48 ms**，各個數值測例逐位元對齊。這些配置留在基準程式。[權重及反向讀數](../results/diamondhill-perf/rocm/parity-ffn-update-pack/) · [反向探針](../results/diamondhill-perf/ffn_backward_overlap_probe.py)

重新合併先前 379 單次更新的 23,832 個 GPU 核心執行區間，首尾 11.505 秒內的未覆蓋時間約 **14.47 ms**。按 39 次區塊、兩次詞表投影、共享 KV 投影和因果注意力，模型算量約 **2.061 GFLOP/token**。同批吞吐追平 4090 需將每步由 **11.52** 壓到 **10.58 秒**，即 MI250 單 GCD 約需 **56.4%** 的標稱稠密 BF16 峰值。此估算採 181.05 TFLOPS 和 FP32 累加，逐項核心仍以實際時序核對。[區間核算](../results/diamondhill-perf/rocm/parity-ffn-update-pack/summary.json) · [MI250 規格](https://www.amd.com/en/products/accelerators/instinct/mi200/mi250.html)

### 單 GCD 的 GQA 前向與 dQ

讓四個 query heads 共用同一個 K/V tile，並在已知完全可見的區塊省掉 causal mask。48 列算子由 **1.450 降到 1.071 ms**，32 列由 **0.982 降到 0.727 ms**。採用更接近既有 AOTriton 捨入的 64-key 版本後，兩種形狀各為 **1.443 → 1.157 ms** 與 **0.983 → 0.788 ms**，輸出的相對 L2 差約 **1.0e-5**。保留現有 dQ、dK、dV pullback，各梯度均另外對 FP32 SDPA 抽樣。訓練評估仍用既有注意力。[算子與重跑入口](../results/diamondhill-perf/rocm/parity-packed-gqa-forward/)

從同一份 `web250m` 49.996 億 token 權重和 AdamW 狀態分別出發，沿用終點 LR `6e-5`、短路徑權重 `0.10`。兩組各用同一份 4.19M-token 診斷資料續跑八步，HIP 2 取後五步，64-key 版本為 **45,348 → 45,991 tokens/s（+1.42%）**。首步抽樣梯度相對 L2 差 **1.77%**，留出深／淺 BPB 差 **−0.0000164／+0.0000058**。兩組保有相同首步起始權重，更新後權重與動量雜湊分歧。兩個從隨機初始化出發的早期八步配對也有差異，吞吐各增 **1.16%／0.88%**。共用 K/V 的版本留在實驗入口。[整步配對與數值稽核](../results/diamondhill-perf/rocm/parity-packed-gqa-forward/summary.json)

HIP 6 以 32 步、取後 24 步複測上述 64-key 前向，為 **45,494 → 45,964 tokens/s（+1.03%）**，達 RTX 4090 的 **92.79%**。首步抽樣梯度相對 L2 差 **0.114%**，隨機初始化後前 32 步的深路徑 CE 最大差 **1.296 nats**。初次 32 步的診斷日誌因執行中的啟動腳本更新而被截斷，表中以重新執行、分派計數完整的一輪為準。[32 步訓練對照](../results/diamondhill-perf/rocm/parity-packed-gqa-forward/summary.json)

獨立調整 dQ，把完全可見的 key tile 與 causal 對角 tile 分開，保留同一 key 加總順序和 BF16 RoPE 捨入。48／32 列的算子由 **1.184 → 1.128 ms／0.799 → 0.761 ms**，輸出逐位元一致。211、379 的各自同卡八步配對以相反順序執行，整步吞吐為 **45,365 → 45,589（+0.49%）** 和 **45,504 → 45,602（+0.22%）**。每組首步完整梯度、更新前後權重、AdamW 動量、逐步訓練指標及留出評估均相同。兩種微批都確認分派到新算子，峰值配置顯存相同。[算子及整步對照](../results/diamondhill-perf/rocm/parity-packed-gqa-forward/summary.json) · [可重跑探針](../results/diamondhill-perf/gqa_query_split_probe.py)

同一 HIP 6、種子 379 的 32 步複核取後 24 步，為 **45,494 → 45,607 tokens/s（+0.25%）**，達同模型 RTX 4090 的 **92.07%**。首步完整梯度、權重及動量雜湊、32 步訓練指標和四次留出評估相同。峰值配置為 **48.40 GiB**。[32 步對照](../results/diamondhill-perf/rocm/parity-packed-gqa-forward/summary.json)

正式入口可用 `--wave64-split-query-mask` 搭配 `--wave64-query-rope`。原生旗標在 HIP 0 的八步配對為 **45,184 → 45,229 tokens/s（+0.10%）**。首步完整梯度、權重及 AdamW 動量、逐步指標與留出評估逐位元一致。獨立的兩步 ROCm 追蹤在 32／48 列各確認 **78／780 次**新核心分派。[訓練旗標](../native_reader_web_train.py) · [原生八步配對](../results/diamondhill-perf/rocm/parity-packed-gqa-forward/summary.json) · [核心分派數](../results/diamondhill-perf/rocm/parity-packed-gqa-forward/native-query-mask-dispatch.json)

共用四個 query heads 的前向保留 AOTriton 0.11.2b 的 128 列遮罩分段及原 FP32 歸約順序，略去已完全蓋住的未來 key tiles。48／32 列的前向由 **1.439 → 1.096 ms／0.980 → 0.744 ms**，輸出和 LSE 在四組輸入（一般、尖峰、並列及帶正負零）逐位元一致。早期掃描有一個工作群組分派設定超過尾端，重測前加上整除檢查。正式入口可選用 `--wave64-shared-query-source`，搭配 `--wave64-query-rope` 和對應上游 `tritonsrc` 目錄。固定 BF16 形狀為 12Q／3KV、頭寬 64、長度 1024、微批 32 或 48。其餘形狀沿用現有 AOTriton 前向。[算子與邊界測例](../results/diamondhill-perf/rocm/parity-aotriton-shared-query/hip6-clip-verified.json) · [原生入口](../native_reader_shared_gqa.py) · [AOTriton 0.11.2b](https://github.com/ROCm/aotriton/tree/dd1b68b604b5258ee7a9f7b66ad95e7a82c18065)

搭配精確 dQ，種子 211 的同卡八步由 **45,354 → 46,085 tokens/s（+1.61%）**。種子 379 在同一 HIP 6 另量 32 步、取後 24 步，達 **46,221 tokens/s**，為同工作量單張 RTX 4090（49,534 tokens/s）的 **93.31%**。同卡同種子較早的 dQ 對照為 45,261 tokens/s。兩組各自每步 524,288 tokens，第一步完整梯度、更新前後權重及 AdamW 動量、所有訓練指標與留出讀數均逐位元一致。峰值配置顯存維持 **48.40 GiB**。[完整訓練配對](../results/diamondhill-perf/rocm/parity-packed-gqa-forward/summary.json) · [重跑入口](../results/diamondhill-perf/rocm/parity-packed-gqa-forward/train.sh)

另以原生旗標在 HIP 4 做四步啟動對照。取兩個計時步為 **45,210 → 45,870 tokens/s**，首步完整狀態與指標一致。使用同一份 49.996 億 token 終點權重和 AdamW 狀態，在 HIP 6 各續八步、取後五步，為 **45,104 → 46,019 tokens/s（+2.03%）**。首步完整梯度、權重及 AdamW 動量、八步訓練讀數和終點留出評估皆逐位元一致。[原生啟動與終點續訓](../results/diamondhill-perf/rocm/parity-packed-gqa-forward/summary.json)

同卡另各追蹤一個原生更新。429 次注意力前向由 **597.49 降到 452.08 ms**，整段注意力由 **2.025 降到 1.880 秒**。GEMM 仍佔約 **7.66／11.35 秒**。追蹤只用於確認兩種微批分派與各核心耗時，吞吐以未追蹤的配對為準。[原生時間線](../results/diamondhill-perf/rocm/parity-packed-gqa-forward/native-aot-timeline.json)

### FFN 的顯式 MFMA、共用尾段與活化值列距

對 Gate/Up 前向各掃 48 種 Gluon 設定，涵蓋不同 MFMA 形狀、warp 布局、工作群組分派與暫存器預取。32,768／49,152 列最快為 **1.883／2.809 ms**，原填充 BLAS 各為 **1.615／2.372 ms**。最快候選的抽樣 FP32 相對 L2 差為 **0.165%／0.169%**，BF16 輸出雜湊有差。前兩次啟動因此版本的 Gluon 參數型別與迴圈 API 失敗，正式讀數取改正後全數有效的一輪。[掃描讀數及重跑命令](../results/diamondhill-perf/rocm/parity-gluon-ffn/) · [Triton Gluon 文件](https://triton-lang.org/main/getting-started/tutorials/gluon/intro.html)

在 36 層網頁模型測兩種共用尾段。深、淺路徑整個尾段沿批次維度合併，由 **45,604 降至 44,381 tokens/s（−2.68%）**。只合併尾段 FFN，保持原注意力反向，為 **45,377 → 45,098（−0.61%）**。兩組各自在同卡取八步中最後五步，兩種微批均確認分派到合併路徑。首步抽樣梯度相對 L2 各差 **0.073%／0.092%**。初次全尾段跑完訓練步時，驗證編譯達到重編譯上限。表列為提高實驗進程的上限後完成訓練及驗證的配對。[整步配對及梯度](../results/diamondhill-perf/rocm/parity-packed-gqa-forward/summary.json)

在 49,152 列保持相同 rocBLAS 解法，聯合掃輸入、權重和輸出列距。Gate/Up 前向在既有權重填充外，再把輸入列距加 64，配對約 **2.362 → 2.320 ms**，輸出逐位元一致。接入模型後，編譯的 RMSNorm 直接寫出新列距，Gate/Up 權重梯度沿用對應布局。種子 211／379 的各自同卡八步配對以相反順序執行，分別為 **44,952 → 45,193 tokens/s（+0.54%）** 與 **45,513 → 45,603（+0.20%）**，峰值配置顯存約多 **0.12 GiB**。兩組各自的首步完整梯度、權重與動量、八步指標及留出評估一致。活化值填充保留在實驗入口。[列距掃描](../results/diamondhill-perf/rocm/parity-gluon-ffn/49152-joint-layout-hip0.json) · [八步對照](../results/diamondhill-perf/rocm/parity-packed-gqa-forward/summary.json)

固定原生 dQ 後，以相反順序做 32 步配對。種子 379 為 **45,261 → 45,649 tokens/s（+0.86%）**，211 為 **45,353 → 45,361（+0.02%）**，各配對的完整更新及評估逐位元一致。另各追蹤第 5 步，Gate/Up 前向共省約 14.8 ms，同一次追蹤的輸入梯度 GEMM 增約 32.5 ms。單步時間線供診斷，長跑吞吐以前表為準。hipBLASLt 掃描中，調整工作群組映射後最快的 Gate/Up 輸入梯度約快 2%–3%，但 BF16 結果有位元差異。保持位元一致的較快權重梯度解法仍使用原有算法。活化值列距與調整工作群組映射保留在基準入口。[32 步對照](../results/diamondhill-perf/rocm/parity-packed-gqa-forward/summary.json) · [單步時間線](../results/diamondhill-perf/rocm/parity-packed-gqa-forward/gate-query-timeline.json) · [hipBLASLt 重播](../results/diamondhill-perf/rocm/parity-lt-runtime-tuning/projections-49152-hip2.json)

按現行列距掃 32、48 列的全部 24 個投影方向，保留前向的 FFN 權重填充。兩次重播均快於首尾參照、逐位元相等、無額外 split-K 或工作群組映射且算法索引不同的候選，只有 32 列 KV 權重梯度 **1033 → 1587**，約 **184.7 → 178.1 µs**。獨立 HIPBLASLt grouped GEMM 也重播混合 Gate/Up＋Down 與同形狀群組，兩種列數的啟發式及全枚舉均列出零個解法。[掃描與分組重播](../results/diamondhill-perf/rocm/parity-lt-runtime-tuning/) · [候選調優表](../results/diamondhill-perf/rocm/parity-lt-runtime-tuning/training-exact-candidate.csv)

把這個調優表和注意力、詞表權重預排合用，在 HIP 6 的 seed 379 做八步配對。兩組都開啟原生共用 GQA 前向、dQ 及 FFN 預排。取暖機後五步，現行配方 **46,360 tokens/s**，額外預排及調優表 **45,804 tokens/s（−1.20%）**。首步完整梯度、更新前後權重、AdamW 狀態雜湊、八步訓練與留出評估均逐位元一致。額外預排留在基準入口。[同卡整步與完整狀態稽核](../results/diamondhill-perf/rocm/parity-packed-gqa-forward/summary.json)

在 HIP 6 重播現行 49,152 列的六項 FFN 投影 GEMM，分趟取三次硬體計數的中位數。Gate/Up 輸入梯度的外部讀寫合計 **1.144 GB**，按該核心的 **2.303 ms** 估算約 **497 GB/s**。MFMA 忙碌週期除以作用週期及該 GCD 的 416 個 SIMDs 後約為 **92.6%**，六項為 **87.3%–92.6%**。這是核心活動期間的計數比例。流量跨趟量測，頻寬為估算，其對照規格為單 GCD **1.6 TB/s**。[投影計數及重跑命令](../results/diamondhill-perf/rocm/parity-ffn-strides/) · [MI250 微架構](https://rocmdocs.amd.com/en/latest/reference/gpu-arch/mi250.html)

SwiGLU 保留原 FP32 算式及 BF16 捨入，改用 Wave64 向量化讀寫。在 49,152 列，前向 **522.3 → 489.7 µs**、反向 **817.6 → 782.9 µs**。32,768 列則為 **351.1 → 330.9 µs／548.7 → 525.5 µs**。兩種訓練形狀及涵蓋全部 65,536 種 BF16 Gate 編碼的測例，輸出與兩個輸入梯度皆逐位元一致。[算子量測](../results/diamondhill-perf/rocm/parity-swiglu-vector-layout/hip4.json) · [向量化探針](../results/diamondhill-perf/swiglu_vector_layout_probe.py)

兩個同卡整步配對各取 16 步中的後 12 步，順序相反。種子 211 的吞吐 **46,045 → 46,065 tokens/s（+0.04%）**，379 為 **46,266 → 46,321（+0.12%）**。首步完整梯度、更新前後權重與 AdamW 動量、16 步訓練指標和留出評估逐位元一致，峰值配置皆為 **48.40 GiB**。兩種微批各確認 624／6,240 次分派。首輪的編譯因可變計數表觸發重編譯，改用固定尺寸表後複測。整步差距小，保留為算子候選。[整步配對](../results/diamondhill-perf/rocm/parity-packed-gqa-forward/summary.json) · [訓練探針](../results/diamondhill-perf/swiglu_vector_train_probe.py)

### 56／64 列微批的共用查詢與 FFN

共用查詢前向和融合 Query RoPE 的反向擴至 56／64 列。56 列改用每 8 個樣本與 KV 頭配對的工作群組分派，64 列沿用 16 個。三組輸入的前向、LSE、dQ、dK、dV 均逐位元一致。前向為 **1.671 → 1.292／1.900 → 1.458 ms**，反向含 delta 與 RoPE 為 **4.149 → 4.071／4.596 → 4.527 ms**。[56／64 列算子](../results/diamondhill-perf/rocm/parity-packed-gqa-forward/wide-gqa-operators-hip6.json)

每步訓練 524,288 tokens，兩個微批各用相同的詞表分塊和調優表配對，取八步中的後五步，次序相反。56 列為 **43,652 → 44,507 tokens/s（+1.96%）**，64 列為 **42,838 → 43,748（+2.12%）**。各自首步完整梯度、更新前後權重及 AdamW 動量、逐步指標和留出集逐位元一致。候選的峰值配置為 **54.77／60.78 GiB**。兩組都低於現行 48 列的 46,221 tokens/s。首輪啟動載到舊訓練入口，調整模組路徑後重跑。擴大分派由 `--wave64-wide-query` 搭配 `--wave64-query-rope` 選用。[整步結果](../results/diamondhill-perf/rocm/parity-packed-gqa-forward/summary.json) · [訓練入口](../native_reader_web_train.py)

另以 PyTorch 實際載入的 rocBLAS 枚舉 57,344／65,536 token 的 12 個 FFN 投影形狀。56／64 列的 Gate/Up 前向各由 **3.111 → 2.888／3.747 → 3.295 ms**，各自最快的輸出有 BF16 位元差異。加入調優表後，現行旗標的八步對照為 **44,507 → 45,108（+1.35%）** 和 **43,748 → 44,729（+2.24%）**。首步抽樣梯度相對 L2 分別差 **0.142%／0.140%**，留出深／淺 BPB 分別差 **−0.0270／−0.0288** 和 **+0.00759／+0.00715**。這些讀數來自單一種子的早期八步，較大的微批與調優表作為對照，單 GCD 吞吐以 48 列配方為準。[投影枚舉](../results/diamondhill-perf/rocm/parity-packed-gqa-forward/wide-ffn-tuning-hip0.json) · [調優表](../results/diamondhill-perf/rocm/parity-packed-gqa-forward/wide-ffn-tuning-hip0.csv) · [整步及梯度稽核](../results/diamondhill-perf/rocm/parity-packed-gqa-forward/summary.json)

dK/dV 的因果對角區塊另做半塊剪裁，對上半部完全不可見的查詢省去 32 列。混合分派保留原有加總順序，32／48 列為 **1.461 → 1.510／2.219 → 2.292 ms**。按 key tile 奇偶拆成兩次發射則為 **1.454 → 1.607／2.218 → 2.373 ms**。最快候選在隨機、尖峰與含正負零梯度的測例中皆逐位元相同。兩種剪裁留在算子探針。[混合分派](../results/diamondhill-perf/rocm/parity-kv-prefetch/half-diagonal-hip4.json) · [拆開發射](../results/diamondhill-perf/rocm/parity-kv-prefetch/half-diagonal-partitioned-hip0.json)

### Gluon Down 投影梯度與 SwiGLU 融合

在 HIP 4 比較 35 組 MFMA 與輸出配置，再掃 24 組載入配置。Down 投影的輸入梯度先捨入 BF16，再在同一核心計算 Gate 與 Up 的梯度。32,768／49,152 列的最快候選為 **1.425／2.129 ms**。現行 TunableOp GEMM 接 Wave64 SwiGLU 為 **1.367–1.370／2.031–2.034 ms**。向量化的兩核心對照為 **1.343–1.348／1.997–1.998 ms**，與現行對照逐位元相同。最快融合候選的完整梯度相對 L2 差約 `3.3e-5`，載入改版最低為 **1.492／2.213 ms**。兩組皆為獨立算子計時，正式 48／32 列配置維持現行 GEMM。[融合候選](../results/diamondhill-perf/rocm/parity-gluon-swiglu-derivative/hip4-default-fma.json) · [載入掃描](../results/diamondhill-perf/rocm/parity-gluon-swiglu-derivative/hip4-loads.json) · [重跑命令](../results/diamondhill-perf/rocm/parity-gluon-swiglu-derivative/reproduce.sh)

### dK/dV 與 Query 投影反向重疊

從 Query RoPE 反向一路計入 Query 投影的輸入與權重梯度，將 dK/dV 放到獨立 stream，分別在 dQ 就緒及 Query 投影反向完成時等待。32 列的單 stream 前後參照為 **2.988–2.995 ms**，延後等待最快 **3.057 ms**。48 列為 **4.455–4.475 ms**，延後等待最快 **4.475 ms**。一般與高優先級兩種配置的五項輸出皆逐位元一致。保留為算子對照。[讀數](../results/diamondhill-perf/rocm/parity-query-pullback-overlap/hip0.json) · [重跑命令](../results/diamondhill-perf/rocm/parity-query-pullback-overlap/reproduce.sh)

### 單 GCD 的 FFN 權重梯度直接累加

前 33 層的 Gate/Up 和 Down 各用一個 FP32 梯度緩衝。每個更新的第一份 BF16 梯度直接複製進緩衝，其餘按原微批順序用 ATen 混合型別加總。共用尾段仍由 autograd 合併兩條路徑的梯度。單測 4,096×768／768×2,048 的累加，由 **51.44–51.80 → 33.18 µs／27.16–27.40 → 14.48 µs**，初次複製和後續加總均逐位元一致。[算子讀數](../results/diamondhill-perf/rocm/parity-packed-gqa-forward/direct-grad-operators-hip6.json)

兩個種子各在同一 GCD 取八步中的後五步，並以相反順序比較，各更新仍為 524,288 tokens。兩組均停用單 rank DDP，只有候選改用 66 個直接累加緩衝。211 的吞吐 **45,831 → 45,879 tokens/s（+0.10%）**，379 為 **45,984 → 46,136（+0.33%）**。首步完整梯度、更新前後權重與 AdamW 動量、八步訓練和留出評估全部相同。峰值配置約 **47.45 GiB**。在 HIP 0 另擷取第 2 步，GPU 核心時間總和 **11,486.8 → 11,471.1 ms**。首輪載入舊訓練入口，移到隔離模組後，兩步測試的留出評估觸發重編譯上限。表列取調整模組路徑與候選編譯快取上限後的完整配對。這項改動保留在單 GCD 的基準入口。[整步配對](../results/diamondhill-perf/rocm/parity-packed-gqa-forward/summary.json) · [第 2 步核心統計](../results/diamondhill-perf/rocm/parity-packed-gqa-forward/direct-grad-trace/) · [訓練探針](../results/diamondhill-perf/ffn_accumulate_train_probe.py)

### 詞表權重欄連續與輸入梯度切分

保持每塊 16,384 tokens、50,257 詞和 logits 列距 50,304。只改前向使用的 BF16 權重副本，前向由約 **11.4 降到 10.5 ms**，相對原版的全量輸出 L2 差 **`2.63e-5`**。掃過 128 個 hipBLASLt 解法後，最快重播為 **10.28 ms**，其中解法 2946 可逐位元重播原輸出，耗時 **11.14 ms**。額外掃欄連續權重的列距與兩塊詞表分割，最快分別為 **10.51／10.54 ms**。把活化值物化成欄連續後，轉排全量 logits 或上游梯度的成本約 **38–46 ms**，超過前向省下的時間。[三項 GEMM 布局](../results/diamondhill-perf/rocm/parity-vocab-transpose/default-hip4.json) · [精確解法掃描](../results/diamondhill-perf/rocm/parity-vocab-transpose/column-algorithms-hip4.json) · [欄距與分割](../results/diamondhill-perf/rocm/parity-vocab-transpose/column-pitch-hip0.json)

輸入梯度另外測了 FP32 累積，最後一次轉回 BF16。將完整詞表拆成對齊的主塊和尾塊後，最快 **13.07 ms**，完整 FP32 輸出再轉型為 **12.94 ms**，原版為 **9.29–9.58 ms**。最快分塊梯度相對原版的 L2 差 **`9.58e-5`**。這組保留為算子對照。[輸入梯度切分](../results/diamondhill-perf/rocm/parity-vocab-transpose/split-dx-hip0.json) · [重跑命令](../results/diamondhill-perf/rocm/parity-vocab-transpose/reproduce.sh)

固定 524,288 tokens／更新，各組八步取後五步。較快的欄連續預設解法，在 211 從頭配對為 **45,989 → 46,318 tokens/s（+0.72%）**，在 379 的 49.996 億 token 續訓配對為 **45,724 → 45,537（−0.41%）**。首步抽樣梯度相對 L2 分別差 **0.077%／0.397%**，續訓留出深／淺 BPB 各差 **−0.0000054／−0.0000133**。同一終點在 HIP 6 改用精確解法 2946，為 **45,649 → 45,846 tokens/s（+0.43%）**，首步完整梯度、權重、AdamW 狀態、八步訓練及留出評估逐位元一致。每個有效候選都確認 512 次欄連續前向與八次刷新。第一輪的測試掛接點未保留類別常數，第二輪依賴張量版本號，這版 fused AdamW 未在更新時遞增該號碼。改在每次更新明確刷新，排除兩個受影響的候選；同配置的獨立對照仍可用。整步讀數保留在基準，正式配方沿用原始權重布局。[同卡配對](../results/diamondhill-perf/rocm/parity-packed-gqa-forward/summary.json) · [精確解法調優表](../results/diamondhill-perf/rocm/parity-vocab-transpose/column-exact.csv) · [訓練探針](../results/diamondhill-perf/vocab_column_train_probe.py)

Qwen3.5-0.8B 在同一 HIP 6 測 6,144 列教師和 12,288 列雙路學生投影，各掃 40 個欄連續解法。最快分別為 **26.01／52.36 ms**，原布局為 **25.75–25.78／51.53–51.59 ms**。投影輸出相對原布局的完整 L2 差約 **`3.4e-5`**。本次僅比較詞表投影，沿用先前的 6,144-token 蒸餾配方。[Qwen 投影重播](../results/diamondhill-perf/rocm/parity-vocab-transpose/qwen-column-algorithms-hip6.json)

### 精確改動合用與實際 FFN 梯度重播

把 66 個 FFN 梯度緩衝、向量化 SwiGLU 和欄連續詞表的精確解法 2946 合用。兩組各在同一 GCD 比較，停用單 rank DDP，每更新 524,288 tokens，取 16 步中的後 12 步。211 從頭訓練為 **45,519 → 45,952 tokens/s（+0.95%）**，379 從 49.996 億 token 權重與 AdamW 狀態續訓為 **45,391 → 45,566（+0.38%）**。兩組以相反順序執行，首步完整梯度、更新前後權重、動量雜湊、16 步指標與留出評估均逐位元一致。峰值配置約增 **0.08 GiB**。首次續訓因停用 DDP 略過權重載入，將載入移至模型初始化後，對照與候選重跑並核對起始權重雜湊。[同卡配對](../results/diamondhill-perf/rocm/parity-packed-gqa-forward/summary.json) · [探針](../results/diamondhill-perf/fineweb_exact_stack_probe.py)

在同一 49.996 億 token 權重擷取 49,152 列微批的 Gate/Up 與 Down 投影輸入梯度。原 GEMM 重播與擷取值逐位元一致。兩者的上游梯度分別只有 **4／201,326,592**、**0／37,748,736** 個精確零。Gate/Up 的原版約 **2.320 ms**，最快欄連續／FP32 分塊各 **2.469／3.031 ms**。Down 的原版約 **1.220 ms**，兩種候選各 **1.383／2.724 ms**。分塊包含逐塊 FP32 累加和最終 BF16 轉型。[真實梯度重播](../results/diamondhill-perf/rocm/parity-packed-gqa-forward/real-pullback-2-379-hip4-native-aot-real-pullback/pullback.json)

### 合併精確詞表交叉熵與梯度寫回

保持 50,257 詞、50,304 列距和原 FP32 歸約順序，將 loss 與 BF16 梯度寫回合在每列。同核心分段讀取詞表，把不足一塊的尾端移到熱迴圈外。全展開版的暫存器溢出使算子超過 22 ms，改用部分展開後，16,384 列由 **5.54 降至 5.27–5.28 ms**，8,192 列由 **2.78 降至 2.65–2.66 ms**。另在 HIP 0 測四倍展開、保留四個 tile，16,384 列由 **5.54 降至 5.25 ms**。兩種列數測一般值、尖峰及忽略標籤，loss、逐列 max／logsumexp 和 BF16 梯度皆逐位元一致，包含原地覆寫 logits。[兩倍展開](../results/diamondhill-perf/rocm/parity-vocab-partial-retention/hip4-tail.json) · [四倍展開](../results/diamondhill-perf/rocm/parity-vocab-partial-retention/hip0-tail-unroll4.json) · [重跑入口](../results/diamondhill-perf/rocm/parity-vocab-partial-retention/reproduce.sh)

從 49.996 億 token 終點在 HIP 4 各續訓八步，取後五步。兩倍展開的算子在實際訓練分派 **512 次**，吞吐 **45,667 → 45,850 tokens/s（+0.40%）**，峰值配置均為 **48.39 GiB**。首步完整狀態、各步訓練指標及留出評估逐位元一致。融合及合用測試各有獨立的基準入口。[續訓配對](../results/diamondhill-perf/rocm/parity-packed-gqa-forward/summary.json) · [訓練探針](../results/diamondhill-perf/vocab_partial_retention_train_probe.py)

### 同一續訓配方合用詞表與 FFN 候選

仍從 49.996 億 token 終點開始，每更新 524,288 tokens，各組取 16 步中的後 12 步。在 HIP 0 固定同一組向量化 SwiGLU、詞表欄連續與直接 FFN 累加，只切換詞表交叉熵，為 **45,460 → 45,506 tokens/s（+0.10%）**。融合核心和欄連續投影各分派 **1,024 次**。首步完整狀態、各步訓練及留出評估逐位元一致。

HIP 6 將合用配方與保留單 rank DDP 的原配方比較，為 **45,662 → 45,675 tokens/s（+0.03%）**，峰值配置 **48.39 → 47.51 GiB**。起始權重相同，首步抽樣梯度相對 L2 差 **3.21%**，終點深／淺留出 BPB 差 **−0.00000125／+0.00000342**。[兩種控制的同卡續訓](../results/diamondhill-perf/rocm/parity-packed-gqa-forward/summary.json)

在 HIP 0 的八步複驗，兩組都保留單 rank DDP 和原 FFN 梯度累加，候選只合用向量化 SwiGLU、精確欄連續詞表投影與融合交叉熵。取後五步為 **45,635 → 45,871 tokens/s（+0.52%）**，峰值配置 **48.39 → 48.46 GiB**。首步完整梯度及更新狀態、八步指標與留出評估逐位元一致。[同卡數值稽核](../results/diamondhill-perf/rocm/parity-packed-gqa-forward/summary.json) · [重跑入口](../results/diamondhill-perf/rocm/parity-packed-gqa-forward/train.sh)

在 HIP 4 從同一份終點權重各追蹤第 2 個更新。SwiGLU 為 **561.16 → 536.62 ms**，詞表交叉熵為 **357.94 → 338.43 ms**，欄連續詞表前向 GEMM 為 **731.85 → 719.40 ms**。詞表交叉熵涵蓋原本的統計與梯度兩種核心，共 **128 → 64 次**分派。候選的所有 GEMM 合計 **7.79 秒**，其中注意力投影與 FFN 等仍占大部分；11.48 秒的重播區間內 GPU 核心忙碌約 **11.45 秒**。追蹤用於歸因，吞吐採獨立配對。[第 2 步核心時間線](../results/diamondhill-perf/rocm/parity-packed-gqa-forward/stack-fused-ddp-timeline.json)

從同一份終點權重做 32 步複測，各取後 24 步，兩顆 GCD 反序執行配置。HIP 0 為 **45,568 → 45,729 tokens/s（+0.35%）**，HIP 6 為 **45,844 → 45,841（−0.01%）**。兩對的首步完整狀態、32 步指標及四次留出評估全部逐位元一致。32 步複測的實測上限為 +0.35%，先前八步為 +0.52%。[32 步配對](../results/diamondhill-perf/rocm/parity-packed-gqa-forward/summary.json)

### FFN 的列縮放 INT8 前向

使用與原訓練相同的 32,768／49,152 列及 Gate/Up、Down 形狀，對每列 BF16 激活及權重獨立取最大絕對值、量化為 INT8，以整數 MFMA 累加，在同一核心解量化回 BF16。抽樣整數乘積與縮放後輸出在所有有效配置均與 FP64 軟體參照一致。對原 BF16 投影，四項相對 L2 差約 **1.11%–1.20%**。含激活量化時，49,152 列的 Gate/Up 為 **2.37 → 2.73 ms**，Down 為 **1.18 → 1.45 ms**；32,768 列為 **1.61 → 1.83／0.79 → 0.99 ms**。此處用合成張量重播算子，權重另行預量化。MI250 的標稱 INT8 和 BF16 矩陣峰值相同。正式訓練沿用 BF16。[算子讀數](../results/diamondhill-perf/rocm/parity-ffn-int8/forward-hip4.json) · [重跑入口](../results/diamondhill-perf/rocm/parity-ffn-int8/reproduce.sh) · [AMD MI250 微架構](https://rocmdocs.amd.com/en/latest/reference/gpu-arch/mi250.html)

### Gate/Up 與 SwiGLU 的 BF16 前向融合

以 Gluon 重播固定形狀，兩項投影在同一工作群組讀取同一塊激活，捨入並寫回 BF16 Gate/Up 供反向使用，同時從暫存器計算 SwiGLU。49152／32768 列最快為 **3.42／2.26 ms**，調優表搭配向量化 SwiGLU 為 **2.86／1.95 ms**。融合的 SwiGLU 與從同一份 BF16 投影另算的輸出逐位元一致；相對原 GEMM，最終激活 L2 差各為 **4.92e-5／4.08e-5**。前兩次啟動缺少遠端模組路徑，補齊後完成兩種形狀的掃描。正式訓練沿用兩核心配置。[算子讀數](../results/diamondhill-perf/rocm/parity-ffn-gate-up-fused/forward-hip4.json) · [重跑入口](../results/diamondhill-perf/rocm/parity-ffn-gate-up-fused/reproduce.sh)

### FFN 權重梯度跨層排程

用 49,152＋32,768 列、四個連續 FFN 的合成梯度重播，讓權重梯度在副串流依原順序累加，輸入梯度鏈繼續往前，直到裁切前才等待完成。單張空閒 4090 反序重跑「Gate/Up、Down 或同時延後」及佇列深度 1、2、4。兩輪合計 36 個比較，輸入梯度、完整 FP32 權重梯度、裁切後的 AdamW 更新及兩項動量皆逐位元相同。使用原梯度儲存區時，兩輪表現最接近的固定配置是雙投影、深度 4，為 **46.43／47.42 ms**，皆落在兩輪串行首尾 **46.49–47.94 ms** 的波動附近。使用獨立暫存區以隔離編譯器儲存區重用時，最快的配置也需 **50.15 ms**。這是 FFN-only 重播，DiamondHill 連線逾時，MI250 整步時間尚無新讀數。[重播程式](../results/diamondhill-perf/ffn_deferred_weight_probe.py) · [正序](../results/diamondhill-perf/4090-fineweb/deferred-ffn-weight/forward.json) · [反序](../results/diamondhill-perf/4090-fineweb/deferred-ffn-weight/reverse.json)

DiamondHill 恢復後，在不同封裝的 HIP 0、4 以相反順序重播。Gate/Up 和 Down 均延後、佇列深度 1 時，四層 FFN 反向由 **53.31 → 51.13 ms** 及 **53.21 → 51.10 ms**，各約快 **4.27%／4.13%**。全部候選的輸入與權重梯度、AdamW 更新和兩項動量均逐位元一致。[MI250 算子結果](../results/diamondhill-perf/rocm/parity-ffn-deferred-weight/summary.json)

HIP 2 的整步反序配對每臂四步、取後兩步，每次更新 524,288 tokens。兩臂都停用 Inductor 暫存區重用和原地覆寫，候選將權重梯度移到副串流，裁切前等待完成。吞吐為 **46,074 → 46,344（+0.59%）** 和 **46,029 → 46,523 tokens/s（+1.07%）**。每個候選臂實際分派 **2,904 次**副串流 GEMM。首步完整梯度、更新前後權重、AdamW 動量、四步訓練及留出讀數均相同。峰值配置 **47.46 → 47.53 GiB**。32 步同卡反序複測已啟動。[整步讀數與稽核](../results/diamondhill-perf/rocm/parity-ffn-deferred-weight/training/summary.json) · [整步探針](../results/diamondhill-perf/ffn_accumulate_train_probe.py)

另在 HIP 0、4 反序重播 Gate/Up、Down 或兩者延後，並交換副串流與主串流 GEMM 的提交次序。最快的輸入梯度先提交配置，只延後 Down 時為 **51.07／50.77 ms**，兩個投影都延後為 **51.27／50.89 ms**。所有測例的數值稽核逐位元成立。HIP 4 已接八步整步配對，比較只延後 Down 與同時延後兩個投影。[提交次序與投影拆解](../results/diamondhill-perf/rocm/parity-ffn-deferred-weight/order/summary.json)

HIP 4 的八步反序整步配對顯示，只延後 Down 時的吞吐分別為 **46,519.6 → 46,358.5（−0.35%）** 及 **46,358.7 → 46,280.6 tokens/s（−0.17%）**。兩個比較的首步完整梯度、更新狀態、訓練及留出讀數均逐位元一致。32 步測試採用同時延後兩個投影的配置。[Down 整步配對](../results/diamondhill-perf/rocm/parity-ffn-deferred-weight/training/down/summary.json)

HIP 2 的 32 步反序配對取後 24 步。兩組為 **46,152.5 → 46,592.0（+0.95%）** 及 **46,102.2 → 46,594.3 tokens/s（+1.07%）**。兩次候選各分派 **23,232** 次副串流 GEMM，首步完整梯度、更新前後權重及 AdamW 動量雜湊、全部訓練與留出指標均逐位元一致。峰值配置 **47.46 → 47.53 GiB**。此配方的最快讀數達同資料、種子、全域批量及路由分組的單張 RTX 4090（49,533.8 tokens/s）的 **94.07%**，差 **0.668 秒／更新**。各裝置使用適合其顯存的微批。實測使用單 rank 訓練，兩臂均停用 Inductor 的暫存區重用及原地覆寫。[完整反序配對](../results/diamondhill-perf/rocm/parity-ffn-deferred-weight/training/long/summary.json) · [4090 對照核對](../results/diamondhill-perf/rocm/parity-ffn-deferred-weight/training/long/cross-platform.json)

在 HIP 0 固定副串流排程，另加向量化 SwiGLU、欄連續詞表投影及融合交叉熵。八步反序比較取後五步，吞吐為 **46,451 → 46,194（−0.55%）** 和 **46,528 → 46,436 tokens/s（−0.20%）**。每臂的首步完整狀態、訓練及留出讀數逐位元一致，三項新增核心都達到預期分派數。第一次傳輸漏帶訓練入口，修正為從 runner 自動納入入口及相依模組後重跑四臂。[疊加配對及分派稽核](../results/diamondhill-perf/rocm/parity-ffn-deferred-weight/training/exact-stack/summary.json)

在 HIP 0 比較第 4 步的 ROCm 時間線。副串流的 **726** 次權重梯度 GEMM 合計 **2.788 秒**，其中 **2.617 秒（93.9%）** 與主串流核心重疊。整步由 **11.450 降至 11.310 秒**。GEMM 執行區間的累加時長由 **7.667 增至 9.799 秒**，SwiGLU 和 RMSNorm 分別多 **149 ms／193 ms**。區間加總包含核心並行時的重複時段，反映資源爭用的可能性。另以區間聯集計算 GPU 忙碌時間，整步取訓練標記。兩臂比較首步完整狀態、五步訓練和留出指標均一致。初次分析因安全路徑忽略腳本目錄而載入失敗，設定明確模組路徑後直接解析已完成的追蹤。[佇列時間與重疊](../results/diamondhill-perf/rocm/parity-ffn-deferred-weight/timeline/timeline.json) · [逐位元稽核](../results/diamondhill-perf/rocm/parity-ffn-deferred-weight/timeline/trace-audit.json)

按主串流核心分類，副串流 GEMM 有 **1.872 秒**與主串流 GEMM 同時執行，另有 **746 ms** 與 SwiGLU 和 RMSNorm 重疊。這次未觀察到與注意力核心重疊。兩個 GCD 各量 16–104 個 CU 位元的副串流遮罩，HIP 查詢值均符合設定。用相同 HIP API 建立含全部 104 個位元的串流，四層 FFN 反向由約 **51 ms 增至 54.5–54.9 ms**。遮罩限制至 96 或 100 個位元時為 **67.0–70.5 ms**。18 個候選的輸入、權重梯度與 AdamW 更新均逐位元一致。首次啟動找不到未附版本的 HIP 函式庫名稱，改用 PyTorch 程序已載入的函式庫後完成兩輪掃描。[完整遮罩對照](../results/diamondhill-perf/rocm/parity-ffn-deferred-weight/cu-mask/summary.json) · [探針](../results/diamondhill-perf/ffn_deferred_cu_probe.py)

另把權重梯度暫存在可容納兩項運算的佇列，等同層注意力反向核心已提交後才送往副串流。HIP 0 八步反序配對為 **46,475 → 46,447（−0.06%）** 和 **46,480 → 46,435 tokens/s（−0.10%）**，兩候選均在注意力提交點送出全部 **5,808** 次 GEMM。梯度、更新權重與 AdamW 動量雜湊、訓練和留出評估一致。HIP 2 的獨立追蹤確認副串流 GEMM 與注意力實際重疊僅 **0.28 ms**。吞吐以 HIP 0 未追蹤的同卡配對為準。[同卡整步配對](../results/diamondhill-perf/rocm/parity-ffn-deferred-weight/training/at-attention/summary.json) · [實際重疊區間](../results/diamondhill-perf/rocm/parity-ffn-deferred-weight/timeline/hold-timeline.json)

固定原副串流排程及佇列深度，在 HIP 4 將主串流優先級設為 `-1`，在 HIP 6 將權重梯度串流設為 `-1`。每臂六步取後四步，主串流為 **−0.003%／+0.316%**，權重梯度串流為 **+0.332%／+0.004%**。兩顆卡的重複控制臂波動約 **0.36%／0.38%**。每臂分派 **4,356** 次副串流 GEMM，首步完整梯度、權重、AdamW 動量雜湊，以及訓練和留出讀數均相同。初次稽核漏讀紀錄中的優先級欄位，修正後沿用已完成的前兩臂並接續反序兩臂。[主串流](../results/diamondhill-perf/rocm/parity-ffn-deferred-weight/training/stream-priority/hip4.json) · [權重梯度串流](../results/diamondhill-perf/rocm/parity-ffn-deferred-weight/training/stream-priority/hip6.json)

在 HIP 4 將 FFN 權重梯度佇列深度由 1 增到 4。兩組同卡反序短測各取四步的後兩步，為 **46,127 → 46,073（−0.12%）** 與 **46,142 → 46,121 tokens/s（−0.04%）**。每臂分派 **2,904** 次副串流 GEMM，首步完整梯度、權重及 AdamW 動量、訓練與留出均逐位元一致，峰值配置均為 **47.53 GiB**。維持深度 1。[反序讀數](../results/diamondhill-perf/rocm/parity-ffn-deferred-weight/training/queue-depth4/hip4.json)

用原追蹤的訓練步標記分解注意力，在副串流配置中，dK/dV 核心 **917.77 ms**，dQ 核心 **462.13 ms**，前向 **453.98 ms**，各呼叫 429 次，其餘約 56 ms 為注意力相關前處理。串行配置的三項為 **918.33／462.39／454.08 ms**。這些是核心區間加總，整步節省以獨立同卡測量為準。[副串流原始追蹤](../results/diamondhill-perf/rocm/parity-ffn-deferred-weight/timeline/deferred-160691_kernel_trace.csv.gz) · [對照追蹤](../results/diamondhill-perf/rocm/parity-ffn-deferred-weight/timeline/isolated-160435_kernel_trace.csv.gz)

在目前最快配方的第 5 步追蹤中，相同 hipBLASLt 核心及工作群組配置的 Gate/Up 權重 GEMM，在副串流呼叫 363 次、平均 **4.79 ms**，在主串流呼叫 66 次、平均 **2.23 ms**。這些是單次 dispatch 時間，重疊區間及兩組所處的反向階段不同。[單步原始追蹤](../results/diamondhill-perf/rocm/parity-packed-gqa-forward/matched-hip2-kernels.csv.gz)

在 32,768／49,152 token 列的 Gate/Up、Down 各重播 48 個算法與 CU 目標值組合。副串流算權重梯度並加回 FP32 緩衝，主串流跑同形狀 dX 及相鄰的 SwiGLU 或 RMSNorm。49,152 列的 Gate/Up 用算法 **670** 和預設 CU 目標，兩次反序配對由 **4.868 → 4.849** 與 **4.859 → 4.851 ms**。兩組輸入的完整 BF16 GEMM 結果與 FP32 累加逐位元一致。32,768 列和 Down 的候選沒有穩定優勢。CU 目標是函式庫的選核及分派提示，耗時以兩條串流完成為準。[重播、候選與位元核對](../results/diamondhill-perf/rocm/parity-packed-gqa-forward/ffn-weight-concurrent-summary.json) · [重跑入口](../results/diamondhill-perf/ffn_weight_concurrent_probe.py)

在 HIP 4 只替換 49,152 列 Gate/Up 權重梯度的算法，六步反序配對各取後四步，為 **46,422 → 46,443（+0.04%）** 和 **46,486 → 46,445 tokens/s（−0.09%）**。兩個候選臂均驗證表內算法為 670，並核對 **1,980** 次符合該列距的副串流呼叫。HIP 6 另把當前 dX 排在上一項 dW 完成等待之前，為 **46,575 → 46,453（−0.26%）** 和 **46,580 → 46,497 tokens/s（−0.18%）**。兩組首步完整梯度、權重及 AdamW 動量雜湊，以及逐步訓練和留出評估均逐位元一致。整步基準沿用算法 337 和原佇列順序。[算法 670 配對](../results/diamondhill-perf/rocm/parity-ffn-deferred-weight/training/weight-overlap/solution-670-hip4.json) · [dX 佇列配對](../results/diamondhill-perf/rocm/parity-ffn-deferred-weight/training/weight-overlap/input-before-wait-hip6.json)

在 HIP 4，將副串流每次 dW 的 BF16 GEMM 結果寫入同一塊 **6 MiB** 緩衝，原有 FP32 累加順序不變。六步反序配對取後四步，為 **46,443 → 46,454（+0.02%）** 和 **46,453 → 46,430 tokens/s（−0.05%）**。首步完整梯度、權重、AdamW 雜湊及逐步訓練和留出評估均逐位元一致。兩組步時接近，正式配方沿用原寫回。[完整配對](../results/diamondhill-perf/rocm/parity-ffn-deferred-weight/training/reader-kv/ffn-reuse-partial-hip4.json)

### 共享 Reader KV 梯度的合流時機

共享 KV 的 21 個 Reader 使用處各自提交梯度，依原反傳順序累加 BF16，在第一個 Reader 返回 Writer 時交付。FP32／BF16 的 CPU 雙路徑圖各用 32 個種子核對，輸入梯度與完整 KV 梯度逐位元一致。正式形狀的對照均使用已驗證的 FFN 副串流配置。HIP 4 在主串流直接累加快 **0.50%／0.19%**，HIP 6 在副串流累加快 **0.22%／0.00%**。四臂各跑四步，取後兩步。每個候選臂都提交 **924** 份梯度、完成 **44** 個共享 KV 合流，首步完整梯度、更新前後權重、AdamW 動量、訓練及留出評估均與同卡基線逐位元一致。[主串流對照](../results/diamondhill-perf/rocm/parity-ffn-deferred-weight/training/reader-kv/hip4.json) · [副串流對照](../results/diamondhill-perf/rocm/parity-ffn-deferred-weight/training/reader-kv/hip6.json) · [重跑入口](../results/diamondhill-perf/reader_kv_deferred_train_probe.py)

在 HIP 6 另追蹤第 4 步，確認 429 次 dK/dV 中有 **231** 次移至副串流。這 231 次共 **675.98 ms**，其中 **652.04 ms（96.5%）** 與主串流重疊，主要重疊 GEMM **453.74 ms** 及 RMSNorm **171.91 ms**。全部 dK/dV 核心的區間加總由 **912.92 增至 1,097.41 ms**，追蹤的整步由 **11.285 增至 11.366 秒**。兩者的差異顯示，同時運行的核心競爭資源會吃掉重疊的時間收益。未追蹤的反序配對用於吞吐判定。[同一更新的串流時間線](../results/diamondhill-perf/rocm/parity-ffn-deferred-weight/training/reader-kv/attention-kv-timeline.json)

將跨 Reader 累加併入 dK/dV 核心寫回，各層仍先將本層的 FP32 求和捨入 BF16，再加進共享梯度。HIP 2 的六步反序配對取後四步，副串流融合版為 **46,628.9 → 46,761.5** 和 **46,634.8 → 46,767.8 tokens/s**，兩次皆快約 **0.285%**。每候選臂提交 1,386 次 Reader KV 梯度，首步完整梯度、參數和 AdamW 動量雜湊，以及訓練和留出集均逐位元一致。[副串流融合短測](../results/diamondhill-perf/rocm/parity-ffn-deferred-weight/training/reader-kv/async-fused.json)

同一 HIP 2 的 32 步反序複驗各取後 24 步，為 **46,667.0 → 46,674.9（+0.02%）** 和 **46,581.9 → 46,775.7 tokens/s（+0.42%）**。每個候選臂提交 **7,392** 次 Reader KV 梯度，完成 **352** 次合流。四臂的首步完整梯度、更新前後權重及 AdamW 動量、逐步訓練及留出讀數逐位元一致。峰值配置增加約 **3.4–7.1 MiB**。候選均值 **46,725.3 tokens/s**，達同工作量 RTX 4090 的 **94.33%**，最佳一臂為 **94.43%**，均值尚差 **0.636 秒／更新**。兩次配對的改善幅度有波動。[四臂及跨裝置對照](../results/diamondhill-perf/rocm/parity-ffn-deferred-weight/training/reader-kv/async-fused-long-hip2.json)

以此配方另取 HIP 2 的第 5 步，與已歸檔 4090 的第 5 步比較。兩者的訓練相容欄位只有實體微批不同。依 GPU 核心首尾，跨度為 **11.194／10.530 秒**，其中無 GPU 工作的時間為 **61／109 ms**。注意力單獨占用約 **1.405／1.186 秒**，MI250 另有 **635 ms** 注意力與其他類核心重疊。GEMM 單獨占用為 **6.909／6.795 秒**，MI250 另有 **1.319 秒** GEMM 與其他類核心重疊。重疊區間只算一次，兩端的核算範圍均為單一步的 GPU 追蹤。[分項時間與交集](../results/diamondhill-perf/rocm/parity-packed-gqa-forward/matched-training-timeline.json) · [原始 ROCm 追蹤](../results/diamondhill-perf/rocm/parity-packed-gqa-forward/matched-hip2-kernels.csv.gz) · [核算程式](../results/diamondhill-perf/web_matched_timeline_probe.py)

同一筆 MI250 追蹤中，11 次共享 KV 合流的最後一個 dK/dV 核心合計 **23.28 ms**，這些區間均沒有主串流 GPU 工作。即使全數重疊，也只相當於該步跨度的 **0.21%**。把等待延到 Writer 實際讀取梯度的配方另做整步配對驗證。[合流區間核算](../results/diamondhill-perf/ffn_deferred_timeline.py)

在 HIP 0 保留同一詞表交叉熵配方，把共享 KV 副串流的等待延至 Writer 反向。兩次反序配對各取暖機後五步，吞吐為 **46,536 → 46,663（+0.27%）** 及 **46,646 → 46,611（−0.08%）**。每個候選臂實際完成 **88** 次 Writer 等待，首步完整梯度、更新前後權重與 AdamW 動量、逐步訓練和留出讀數均逐位元一致。峰值配置約 **47.53 GiB**。配對改善方向不一致，訓練基準維持原等待點。[整步配對](../results/diamondhill-perf/rocm/parity-ffn-deferred-weight/training/reader-kv/writer-wait-hip0.json)

HIP 0 兩臂的第 4 步追蹤，各記到 **429** 次 dK/dV，含副串流 **231** 次與合流前的最後 **11** 次。後者未與主串流重疊的時間從 **23.58 ms 降至 0.01 ms**，但含 GPU 追蹤的標記步時仍是 **11.2793／11.2795 秒**。[等待點配對追蹤](../results/diamondhill-perf/rocm/parity-ffn-deferred-weight/training/reader-kv/reader-kv-writer-wait-timeline.json)

按 HIP 2 第 5 步的共享 KV 反傳提交順序分組，前六次的副串流核心共 **162.58 ms**，與主串流 GEMM／RMSNorm 的交集為 **139.88／19.20 ms**。第 7–20 次共 **472.34 ms**，對應交集為 **312.16／138.46 ms**。訓練探針可分別只將這兩段之一移到副串流。在切回主串流時等待該段完成，維持原 BF16 加總順序。HIP 0、4 分別啟動兩種配方的反序配對。[原始核心時間線](../results/diamondhill-perf/rocm/parity-packed-gqa-forward/matched-hip2-kernels.csv.gz) · [重跑入口](../results/diamondhill-perf/rocm/parity-packed-gqa-forward/screen.sh)

在 HIP 6／4 將 LSE 預先換成以 2 為底，讓 dQ 和 dK/dV 讀取同一份 FP32 統計，另測把 LSE 與 delta 打包成 64 位元。32 列的完整反向由 **2.300** 增至 **2.316／2.307 ms**，48 列由 **3.482** 增至 **3.526／3.528 ms**。一般及尖峰測例的 dQ 均逐位元一致，dK 與 dV 均有位元差。首次編譯的兩個回傳分支型別不同；統一回傳點後取得完整讀數。基準使用原統計布局，實驗變體由獨立補丁產生。[算子原始配對](../results/diamondhill-perf/rocm/parity-packed-gqa-forward/attention-shared-stats-summary.json) · [實驗補丁](../results/diamondhill-perf/rocm/parity-packed-gqa-forward/attention-shared-stats.patch)

HIP 4 的主串流融合版各取八步中的後五步，兩個反序比較為 **46,354.6 → 46,343.5（−0.02%）** 和 **46,501.5 → 46,587.4 tokens/s（+0.18%）**。首步和訓練讀數均逐位元一致，每候選臂提交 1,848 次 Reader KV 梯度。32 步複驗採副串流融合版。[主串流融合短測](../results/diamondhill-perf/rocm/parity-ffn-deferred-weight/training/reader-kv/serial-fused.json)

在 HIP 6／4 各重播 32／48 列的共享 KV。七種排列的注意力輸出、LSE 及 dQ／dK／dV 均逐位元一致。把一次排列複製攤到 21 個 Reader 後，最快的連續 head-major 前反向為 **3.047／4.589 ms**，原排列首尾均值為 **3.057／4.594 ms**。這是算子級數字，實際訓練沿用原排列。[排列耗時及逐位元稽核](../results/diamondhill-perf/rocm/parity-packed-gqa-forward/attention-bank-layout-summary.json)

將副串流的等待點移到 delta 就緒後、dQ 之前，讓 Reader 的 dK/dV 可與同次 dQ 執行重疊。HIP 6 的六步反序配對各取後四步，吞吐為 **46,478 → 46,571（+0.20%）** 和 **46,560 → 46,377 tokens/s（−0.39%）**。每個候選臂使用 **1,386** 次提前事件，完成 **66** 次 KV 合流。首步完整梯度、更新前後權重、AdamW 動量及訓練和留出資料均逐位元一致。兩次加速方向不一致，基準維持原等待點。[整步反序配對](../results/diamondhill-perf/rocm/parity-ffn-deferred-weight/training/reader-kv/prequery-event-hip6.json)

同一步的兩條副串流沒有可量的彼此重疊，各自與主串流重疊 **2.713 秒（FFN）／0.634 秒（Reader KV）**。以同一條副串流依序執行兩者後，HIP 4 的八步反序配對各取後五步，為 **46,548 → 46,621（+0.16%）** 和 **46,456 → 46,648 tokens/s（+0.41%）**。每個候選臂均核對同一條副串流、**5,808** 次 FFN GEMM 和 **1,848** 次 Reader KV 梯度分派。完整首步梯度、權重與 AdamW 狀態，以及逐步訓練和留出讀數逐位元一致。峰值配置約 **47.53 GiB**，兩個基線相差 **0.20%**。原追蹤支持從排程與等待點解讀差異。[整步反序配對](../results/diamondhill-perf/rocm/parity-ffn-deferred-weight/training/reader-kv/common-stream-hip4.json)

HIP 6 的 16 步反序複測取後 12 步，分別為 **46,625 → 46,671（+0.10%）** 和 **46,669 → 46,668 tokens/s（−0.001%）**。首步完整狀態、訓練及留出讀數逐位元一致，兩個基線相差 **0.09%**。長測未重現短測的改善幅度，正式配方繼續使用兩條副串流。[長測配對](../results/diamondhill-perf/rocm/parity-ffn-deferred-weight/training/reader-kv/common-stream-16-hip6.json)

只將前六次共享 KV 反傳移到副串流時，HIP 0 的兩個配對慢 **0.13%／0.53%**。只移第 7–20 次時，HIP 4 的兩個配對慢 **0.23%／0.38%**。每臂取暖機後五步，候選分派 **528／1,232** 次副串流核心，各候選臂都執行 **88** 次切回等待。首步完整狀態、訓練曲線及留出讀數逐位元一致，沿用原本的副串流排程。[HIP 0](../results/diamondhill-perf/rocm/parity-ffn-deferred-weight/training/reader-kv/side-window-hip0.json) · [HIP 4](../results/diamondhill-perf/rocm/parity-ffn-deferred-weight/training/reader-kv/side-window-hip4.json)

### 成對欄位的 Gate/Up 融合

把同一激活的 Gate 和 Up 欄映射到單一矩陣累加器。先分別捨入 BF16，照原順序儲存供反向使用，同時在暫存器內算 SwiGLU。單張空閒 4090 用兩個執行順序測 32,768／49,152 列。維持原權重布局，固定候選的前向加 SwiGLU 為 **1.285–1.309／1.951–1.972 ms**，兩個單獨核心的首尾對照為 **1.698–1.745／2.521–2.586 ms**。兩輪所有有效配置的完整投影、SwiGLU、dX、dW 都逐位元相等。另測 16,384 列與密集權重，候選為 **0.663 ms**，對照 **0.884–0.885 ms**。[算子程式](../results/diamondhill-perf/gate_up_paired_mfma_probe.py) · [正序／反序](../results/diamondhill-perf/rocm/parity-paired-gate-up/operator-4090/) · [16,384 列](../results/diamondhill-perf/rocm/parity-paired-gate-up/operator-4090/micro16.json)

以同一份本機 Triton 3.6 編譯器離線產生 gfx90a 指令。相同 64 列、32 對欄、32 個 K 元素和 4 個 wave 的 tile，雙累加器的 VGPR 為 **94**，新核心兩級／一級流水為 **60／54**。LDS 分別是 **4／8／4 KiB**，三者都無暫存器溢出。64 對欄的兩級候選由 **108 降至 88 VGPR**，LDS 從 **8 增至 12 KiB**。這些是編譯產物的資源數字。DiamondHill 的 SSH 仍逾時，尚無 gfx90a 實機耗時或數值結果。[同 tile 編譯比較](../results/diamondhill-perf/rocm/parity-paired-gate-up/offline/gfx90a.json) · [流水級數](../results/diamondhill-perf/rocm/parity-paired-gate-up/offline/gfx90a-stages.json)

在同一資料摘要、同初始權重、同卡的 4090 FineWeb 配對，每次更新 524,288 tokens，微批 16。六步主測由 **50,656 → 51,153 tokens/s（+0.98%）**，四步同反向實作的診斷由 **49,692 → 51,078（+2.79%）**。兩組峰值配置皆為 **20.79 GiB**。首步抽樣梯度相對 L2 差為 **0.101%／0.086%**，完整更新及動量雜湊有差。六步的深／淺留出 BPB 分別高 **0.0181／0.0156**，四步的同反向診斷分別低 **0.1458／0.1862**。另外，以原版殘差流重播首個真實微批的 39 次 Gate/Up，eager 投影及 SwiGLU 全部逐位元相同。[整步與數值配對](../results/diamondhill-perf/rocm/parity-paired-gate-up/training-4090/summary.json) · [首個真實微批](../results/diamondhill-perf/rocm/parity-paired-gate-up/real-inputs/real-inputs.json)

### 融合核心的決定性反向核對

在固定 cuBLAS 工作區及同一份真實微批下，依序比較原版、融合、融合、原版。一般算法的四次前向全等。同一路徑重跑的抽樣梯度相對 L2 差為 **0.313%–0.392%**，原版與融合的兩次差為 **0.306%–0.359%**。開啟決定性算法後，四次重跑的 **241 個參數梯度**皆逐位元一致。另在相同批量、長度和 head 配置孤立重跑 CUDA FlashAttention。一般算法下 `dQ` 有四種雜湊，前向、`dK` 和 `dV` 各有一種。決定性模式下四項均各有一種。[一般算法](../results/diamondhill-perf/rocm/parity-paired-gate-up/reproducibility-4090/normal.json) · [決定性重播](../results/diamondhill-perf/rocm/parity-paired-gate-up/reproducibility-4090/deterministic.json) · [FlashAttention 隔離對照](../results/diamondhill-perf/rocm/parity-paired-gate-up/reproducibility-4090/attention.json)

同卡決定性整步配對每更新 **524,288 tokens**，兩邊共用反向實作，只切換前向融合。第 2 步的完整梯度、更新前後權重及 AdamW 動量逐位元一致，四步訓練指標和留出評估全部相同。取最後兩步，為 **46,535 → 47,770 tokens/s（+2.65%）**，峰值配置均為 **20.83 GiB**。這是 4090 決定性模式的短測。32 對欄的一級流水已接入 gfx90a 實機重跑入口，本機形狀重播的數值也逐位元一致。DiamondHill 的 SSH 仍逾時。[完整更新與吞吐](../results/diamondhill-perf/rocm/parity-paired-gate-up/training-4090/deterministic/summary.json) · [流水級數重播](../results/diamondhill-perf/rocm/parity-paired-gate-up/operator-4090/pipeline-stages.json) · [實機重跑入口](../results/diamondhill-perf/rocm/parity-packed-gqa-forward/train.sh)

### Down 殘差加法的兩個融合位置

先在實際 32,768／49,152 列形狀重播 Down GEMM，讓 FP32 累加結果先捨入 BF16，再於同一核心做 BF16 殘差加法。4090 反序配對中，同一組 128×128 tile 的合計時間約 **0.80–0.81 → 0.63–0.66 ms**／**1.19–1.21 → 0.92–0.93 ms**。用同一個 Triton GEMM 的捨入結果另行加殘差，兩個形狀和全部配置皆逐位元一致。和原 cuBLAS 投影相比，約 **0.069%** 的投影元素有差，接殘差後約 **0.006%**。以原投影的負值做殘差也重現了 GEMM 差異。gfx90a 的 24 組候選皆離線編譯成功且無 spill，DiamondHill 的 SSH 逾時，尚未量測 AMD 延遲。[算子與數值核對](../results/diamondhill-perf/rocm/parity-down-residual/) · [重跑入口](../results/diamondhill-perf/down_residual_probe.py)

在 DiamondHill HIP 6 用正式 TunableOp 表重播同一個融合 GEMM。32,768 列最快配置是 **0.904 ms**，BLAS 加殘差首尾均值 **0.911 ms**。49,152 列則是 **1.374／1.356 ms**。兩種微批各 24 個配置的融合捨入均與各自 Triton 投影接獨立殘差逐位元相同，但最快配置與調優 BLAS 接殘差有 **299／458** 個輸出元素不同。訓練維持調優 BLAS。[32,768 列](../results/diamondhill-perf/rocm/parity-down-residual/gfx90a-hip6-32768.json) · [49,152 列](../results/diamondhill-perf/rocm/parity-down-residual/gfx90a-hip6-49152.json)

另一個位置把 Down 的殘差加法併入下一層的 RMSNorm，保留 GEMM 路徑。在 4090 的算子重播，跨層融合需開啟 Inductor 的 `emulate_precision_casts` 才能保持兩個前向輸出逐位元一致。兩臂同樣開啟時，兩種形狀的全部輸出、兩項 BF16 輸入梯度和 FP32 RMSNorm 權重梯度一致。49,152 列的前反向合計，在兩輪各取兩個區塊的中位數為 **935 → 732 µs**／**947 → 768 µs**。32,768 列反向時間受量測次序影響較大，兩輪均保留於原始紀錄。[算子配對](../results/diamondhill-perf/rocm/parity-down-residual/) · [重跑入口](../results/diamondhill-perf/residual_next_norm_probe.py)

同卡 4090 的 FineWeb 整步短測每次更新 **524,288 tokens**，微批 16，兩組均啟用決定性算法與精度轉換模擬。取四步中的後兩步，吞吐為 **48,783 → 48,569 tokens/s（−0.44%）**，峰值配置均為 **20.83 GiB**。第 2 步完整裁切後梯度、更新前後權重、AdamW 動量雜湊相同，四步訓練指標和留出評估完全相等。此輪整步未重現算子提速。MI250 預設配方仍以已驗證的 32 步讀數為準。對應 gfx90a 試驗入口為 `native-aot-residual-separate` 與 `native-aot-residual-merged`。[整步配對](../results/diamondhill-perf/rocm/parity-down-residual/training-4090/summary.json) · [重跑入口](../results/diamondhill-perf/rocm/parity-packed-gqa-forward/train.sh)

DiamondHill 的 HIP 4 另重播 49,152 列，兩臂均啟用精度轉換模擬。局部前反向合計為 **761 → 602 µs** 及 **755 → 617 µs**，殘差、正規化輸出及全部梯度逐位元一致。相同變更疊到 HIP 6 的副串流配方後，首組六步配對取後四步為 **46,472 → 46,141 tokens/s（−0.71%）**。首步深／淺 CE 和路由 BCE 相同，裁切後抽樣梯度相對 L2 差 **0.064%**，完整梯度、更新後權重及 AdamW 動量雜湊有差。整步稽核在第一組後停止，正式配方維持原邊界。[算子配對](../results/diamondhill-perf/rocm/parity-down-residual/next-norm-matched-hip4.json) · [整步配對](../results/diamondhill-perf/rocm/parity-ffn-deferred-weight/training/reader-kv/residual-boundary-matched-hip6.json)

### 在 dQ 內計算 softmax delta

利用 dQ 已讀取的上游梯度，與注意力輸出相乘並沿通道加總。dQ 寫出 delta，後續同一 stream 的 dK/dV 直接讀取。既有 MI250 時間線中，429 個獨立 delta 核心合計 **56.23 ms／更新**。[原始時間線](../results/diamondhill-perf/rocm/parity-packed-gqa-forward/native-aot-trace/native-aot-shared-query/DiamondHill/957985_kernel_stats.csv)

4090 以同卡反序重播 12Q／3KV、頭寬 64、序列 1024，兩個微批均測 sequence-major 與 head-major 的上游梯度。Sequence-major 的完整注意力反向，32 列為 **1.613–1.615 → 1.514–1.520 ms**，48 列為 **2.311–2.312 → 2.174–2.177 ms**。隨機輸入和帶正負零及尺度突變的上游梯度，兩個布局和兩個微批的 delta、dQ、dK、dV 皆逐位元一致。另在真實 FineWeb 的八列微批上重播全部 39 次注意力呼叫，四項輸出亦全部一致。較大的 16 列真實擷取因 eager 圖顯存不足退出，完整算子計時仍使用 32／48 列。[正序](../results/diamondhill-perf/rocm/parity-query-delta/4090.json) · [反序](../results/diamondhill-perf/rocm/parity-query-delta/4090-reverse.json) · [真實微批](../results/diamondhill-perf/rocm/parity-query-delta/fineweb-4090.json)

以 Triton 3.6 離線編譯 gfx90a，兩個上游梯度布局的獨立與融合 delta 都採相同的通道歸約布局。dQ 佔用均為 **16 KiB LDS**、零 spill，sequence-major 為 **160 → 161 VGPR**，head-major 為 **165 → 161 VGPR**。對應實機入口為 `native-aot-query-delta`，對照 `native-aot-shared-query`。DiamondHill SSH 仍逾時，MI250 的梯度與整步吞吐留待實測。[離線編譯](../results/diamondhill-perf/rocm/parity-query-delta/gfx90a.json) · [整步入口](../results/diamondhill-perf/rocm/parity-packed-gqa-forward/train.sh)

### 成對 MFMA 與跨 tile 保留 dK/dV 累加器

先把兩個分數矩陣乘法、兩個梯度矩陣乘法分別改為 batched dot，保留逐頭與逐 tile 的加總順序。同卡 4090 在 32／48 列、兩種執行次序下，最快的直接成對候選仍慢 **約 59%**，且完整 dK/dV 皆有 BF16 位元差。gfx90a 離線產物也顯示，兩個分數矩陣中間要交換 wave 的資料。48 列的兩 wave 分數成對配置有 **36 個 spill**，原配置為零。[正序](../results/diamondhill-perf/rocm/parity-kv-pair/4090.json) · [反序](../results/diamondhill-perf/rocm/parity-kv-pair/4090-reverse.json) · [編譯配置](../results/diamondhill-perf/rocm/parity-kv-pair/gfx90a.json)

Gluon 候選在進入查詢迴圈前先把 K/V 轉成成對 MFMA 布局，並讓兩個 FP32 累加器一直保持在該布局。48 列兩 wave 候選由 **234 降至 218 VGPR**，維持零 spill。靜態 LDS 讀指令數 **112 → 56**，寫指令數 **40 → 56**，barrier **15 → 19**，LDS 配置 **8 → 16 KiB**。這些是離線指令數，實際執行次數依迴圈而定。基準入口 `native-aot-kv-persistent` 只替換 48 列微批，獨立試驗可先核對兩種微批的完整梯度及算子耗時。DiamondHill SSH 仍逾時。[編譯讀數](../results/diamondhill-perf/rocm/parity-kv-pair/gfx90a.json) · [獨立試驗](../results/diamondhill-perf/attention_kv_pair_probe.py) · [整步入口](../results/diamondhill-perf/rocm/parity-packed-gqa-forward/train.sh)

### 同 GCD 正反序複測

`abba.py` 在同一 GCD 依序執行原版、候選、候選、原版。各臂從相同初始化或同一終點接續，鎖定資料摘要、微批、更新數、暖機與計時步數。腳本從逐步紀錄重算吞吐，檢查整步雜湊與完整訓練和留出指標，並核對候選在主微批和尾批的核心分派次數。執行期間固定啟動腳本內容，另核對 OAM UUID 與實驗 Python 原始碼摘要。第一組有數值分歧時，寫出原有兩臂的報告。[複測入口](../results/diamondhill-perf/rocm/parity-packed-gqa-forward/abba.py)

已用早先的兩組 32 步實測檢查報告，兩組各有 24 個計時步，讀數分別為 **+0.353%** 和 **−0.007%**，完整更新與評估均一致。以同一封存資料測試四臂啟動順序，並確認資料與計時記錄不符、或尾批少分派時會報錯。新增的 `native-aot-paired-gate-up-delta` 會同時啟用成對 Gate/Up 與 dQ delta 融合，兩項的分派都要獨立通過核對。合用入口只完成呼叫及作用域測試，實機的梯度和吞吐待 DiamondHill 恢復 SSH 後量測。[HIP 0 審核](../results/diamondhill-perf/rocm/parity-packed-gqa-forward/abba-archive-audit-hip0.json) · [HIP 6 審核](../results/diamondhill-perf/rocm/parity-packed-gqa-forward/abba-archive-audit-hip6.json) · [訓練入口](../results/diamondhill-perf/rocm/parity-packed-gqa-forward/train.sh)

### 恢復連線後的成批複測

以 `deploy-screen.py` 把訓練與探針依賴包成約 **87 KB**，由一次 SSH 傳輸、核對摘要，再以 `setsid` 啟動背景工作。同一標籤可查進度，完成後用一次 SSH 收回小型日誌及評估結果。前兩次預檢分別在系統 AMD SMI 的匯入環境、以及舊版訓練入口的參數解析退出。工具現在隔離 AMD SMI 的 Python 環境，並按來源匯入關係收齊實驗程式。[成批部署與回收](../results/diamondhill-perf/rocm/parity-packed-gqa-forward/deploy-screen.py)

`deploy-screen.py` 的 `--status` 和 `--collect ARCHIVE` 可讓多個標籤共用一條 SSH 連線。批次輪詢已驗證可同時讀到兩個仍在執行的作業步數。批次回收先確認每個作業都已結束，並核對封包內的完成紀錄，實測一次收回兩組報告及三張卡的配對結果。[成批查詢與回收](../results/diamondhill-perf/rocm/parity-packed-gqa-forward/deploy-screen.py)

四顆空閒封裝各用一個 GCD，對照相同的 FineWeb 36 層雙路徑、524,288 tokens／更新，四步取後兩步。Gate/Up 32 對欄 **46,052 → 40,836 tokens/s（−11.33%）**，加上融合 delta 的 64 對欄 **46,280 → 42,430（−8.32%）**，保留 dK/dV 累加器 **46,269 → 43,294（−6.43%）**。三組的梯度及 AdamW 雜湊均有差。Gate/Up 兩組因審核程式把展平後的 token 列數當作序列數，結束訓練後提前退出審核。已修正單位，直接用原始日誌完成重算。

融合 delta 的單項改動數值逐位元一致。正反序為 **45,841 → 44,129（−3.74%）** 和 **45,989 → 44,207（−3.87%）**。獨立 MI250 重播也確認，48 列的「delta 準備＋dQ」由約 **1.26 增至 2.33 ms**，兩種布局的三項注意力梯度均相同。[整步及算子結果](../results/diamondhill-perf/rocm/parity-packed-gqa-forward/screen-20261203t133847760z-r2a-summary.json)

保留獨立 delta 核心，以四 wave 按樣本集中派發相鄰 head。正常和含正負零、尺度擾動的梯度皆逐位元一致。32 列最快配置由 **90.8–94.2 降至 87.2–87.9 µs**，48 列由 **142.3–142.8 降至 132.8–133.1 µs**。以正式微批數估計每步約節省 **4 ms**，約占總步時 **0.035%**。獨立核心的數字與整步吞吐分開記錄。[算子摘要](../results/diamondhill-perf/rocm/parity-packed-gqa-forward/screen-20261203t133847760z-r2a-summary.json) · [重播程式](../results/diamondhill-perf/attention_delta_schedule_probe.py)

把上述分派接入 HIP 0 的同卡四臂正反序整步對照，兩輪分別為 **46,066 → 45,809（−0.56%）** 和 **46,011 → 45,820 tokens/s（−0.42%）**。四臂的梯度、更新權重、AdamW 動量、訓練及留出指標逐位元一致。此設定保留為算子與整步差異的實測紀錄。[整步摘要](../results/diamondhill-perf/rocm/parity-packed-gqa-forward/screen-20261203t133847760z-r2a-delta-summary.json)

### FFN 反向 GEMM 的等價轉置

以 HIP 0 測輸入梯度、HIP 4 測權重梯度。32,768／49,152 列各重播 Gate/Up 與 Down，交換兩個 BF16 矩陣的順序及轉置方向，再還原訓練所需布局。rocBLAS、PyTorch 計入整段時間。hipBLASLt 將 GEMM 與還原布局分開計時後相加。49,152 列的 Gate/Up 輸入梯度基準 **2.322 ms**，候選最快的 GEMM 為 **2.397 ms**，含轉排為 **4.480 ms**。Gate/Up 權重梯度含 BF16 轉 FP32，基準 **2.337 ms**，候選最快 **2.444 ms**。八種形狀中，只有 32,768 列的 Down 權重梯度找到逐位元一致的轉置候選，含轉排為 **0.850 ms**，基準為 **0.811 ms**。[摘要與原始回收檔](../results/diamondhill-perf/rocm/parity-packed-gqa-forward/ffn-gradient-orientation-summary.json) · [重跑程式](../results/diamondhill-perf/ffn_gradient_orientation_probe.py)

另讓 hipBLASLt 直接寫入行優先目的張量。首次讀到錯誤結果後，在重跑配置加上獨立的輸出保護區，對每個候選清零後重播並核對 FP32 抽樣參照。八種形狀共重播 **56 個**回報成功的解法，**0 個**通過數值和寫入範圍檢查。兩個 Down 權重梯度形狀共 **24 個**候選寫入了邏輯矩陣末端後的保護區。結果只涵蓋已重播的解法與目前的 ROCm 版本。[直接寫回稽核](../results/diamondhill-perf/rocm/parity-packed-gqa-forward/ffn-gradient-orientation-summary.json)

把先前兩平台的 FFN 算子重播按正式微批折算成每次更新，約 **604 ms** 的差距可拆為前向 **300 ms**、輸入梯度 **170 ms**、權重梯度 **134 ms**。這是按呼叫次數外推的診斷值，使用當時各自的調優設定。當時的 32 步讀數為單 GCD **46,221 tokens/s**、RTX 4090 **49,534 tokens/s**，相差約 **0.76 秒／更新**。[重播與外推](../results/diamondhill-perf/rocm/parity-packed-gqa-forward/ffn-gradient-orientation-summary.json) · [端到端訓練記錄](../results/diamondhill-perf/rocm/parity-packed-gqa-forward/summary.json)

### FFN 前向分塊與權重位址

在 HIP 0／4 分別重播 49,152／32,768 列的完整 Gate/Up、SwiGLU 和 Down 前向。沿 token 維分成 512 到 16,384 列，測依序完成、提前計算 SwiGLU，以及由第二條 stream 提前執行 SwiGLU 或連同 Down。各測 **54 種**配置，各有 **24 種**的三個完整張量逐位元一致。兩個微批最快的逐位元一致候選都用 16,384 列分塊及原 rocBLAS 解法，49,152 列由 **4.044 → 4.095 ms**，32,768 列由 **2.745 → 2.771 ms**。參照值取掃描首尾的平均。[前向重播及原始紀錄](../results/diamondhill-perf/rocm/parity-packed-gqa-forward/ffn-forward-schedule-summary.json) · [重跑程式](../results/diamondhill-perf/ffn_forward_pipeline_probe.py)

再以 HIP Graph 重播兩種較大的分塊，隔離主機逐次提交的影響。兩個微批的八種配置都保有逐位元一致輸出。最佳配置把 SwiGLU 搬到第二條 stream，49,152 列為 **4.042 → 4.070 ms**，32,768 列為 **2.740 → 2.759 ms**，各慢約 **0.7%**。[Graph 實測](../results/diamondhill-perf/rocm/parity-packed-gqa-forward/ffn-forward-schedule-summary.json)

另外固定 Gate/Up 的原 rocBLAS 解法與 BF16 權重，在 HIP 2／6 各掃 **29 種**列距或起始位址。首尾對照後，最快逐位元一致候選的耗時降幅，49,152 列為 **0.06%**，32,768 列為 **0.34%**。這輪是合成張量的算子診斷，保留區域配置、地址與重播數值供查核。[配對摘要](../results/diamondhill-perf/rocm/parity-packed-gqa-forward/ffn-forward-schedule-summary.json) · [位址探針](../results/diamondhill-perf/ffn_weight_address_probe.py)

用原 rocBLAS GEMM 產生交錯的 Gate/Up 欄位，SwiGLU 反向直接寫回原布局，供兩個反向 GEMM 使用。32,768 列最短逐位元一致的投影與 SwiGLU 前反向合計 **2.504 → 2.476 ms**，每次權重重排另需 **27.9 µs**。49,152 列逐欄交錯使兩路投影各有約 1.37 萬個 BF16 元素變動；同序權重複製和重跑均逐位元一致。以 1,024 欄一組可恢復逐位元一致，合計 **3.702 → 3.660 ms**；沿用原布局但改成同樣的 4,096 元素啟動配置也達 **3.663 ms**。各布局的啟動配置在涵蓋所有 BF16 Gate 編碼的測例上都與標準激活前反向相同。結果涵蓋投影與激活算子，完整反向 GEMM 另計。[布局、啟動配置與位元核對](../results/diamondhill-perf/rocm/parity-packed-gqa-forward/ffn-interleaved-swiglu-summary.json) · [重跑程式](../results/diamondhill-perf/ffn_interleaved_swiglu_probe.py)

在原布局上把 SwiGLU 啟動配置由 2,048 改為 4,096 個元素。FineWeb 完整訓練步的兩次相鄰比較為 **−0.06%／+0.28%**，每臂只取四個暖機後更新。全部訓練指標、評估及期末完整梯度、參數與 AdamW 雜湊相同。候選仍為實驗選項。[整步配對](../results/diamondhill-perf/rocm/parity-ffn-deferred-weight/training/reader-kv/wide-swiglu-hip2.json)

SwiGLU 反向共用一次分母倒數，再以兩次 FMA 修正商。32,768／49,152 列合成重播的核心耗時由 **554.9／821.8 µs** 降到 **532.5／784.4 µs**。逐位元核對涵蓋兩個實務形狀的全部輸入梯度，另枚舉 Gate 和上游梯度的 **4,294,967,296** 組 BF16 編碼，Up 梯度皆一致。直接用乘法共用倒數的版本另有 BF16 捨入差異。[算子計時及位元核對](../results/diamondhill-perf/rocm/parity-packed-gqa-forward/ffn-swiglu-reciprocal-summary.json) · [重跑入口](../results/diamondhill-perf/swiglu_reciprocal_probe.py)

在 HIP 4 保持前向及其他訓練算子相同，只替換 SwiGLU 反向。兩次整步配對分別為 **46,483 → 46,350（−0.29%）** 與 **46,484 → 46,387 tokens/s（−0.21%）**，每臂取四個暖機後更新。候選分派次數符合預期，逐步指標、評估、首步完整梯度、權重與 AdamW 雜湊均相同。調優配方維持原核心。[整步配對](../results/diamondhill-perf/rocm/parity-ffn-deferred-weight/training/reader-kv/reciprocal-swiglu-hip4.json)

### 詞表交叉熵的暫存器和 LDS 配置

同一個 50,257 詞的交叉熵，各在 HIP 0／4 測 16,384／8,192 列。把 512 個邏輯 lane 分成 1,024 個實體 lane，每個 lane 保存兩個 BF16 logits，保留原本的 FP32 歸約順序。四種保留量中最快為 **5.809／2.905 ms**，原生兩核參照為 **5.545／2.781 ms**。保留整列的候選使用 **107 個 VGPR**，編譯器回報 26 個 SGPR spill，沒有 VGPR spill。[分攤程式](../results/diamondhill-perf/vocab_pair_ce.hip) · [計時和資源報告](../results/diamondhill-perf/rocm/parity-packed-gqa-forward/vocab-cache-layout-summary.json)

維持 512 個實體 lane，改把部分 logits 留在 LDS。把每個工作群組末端的 16 組 packed values 改為重讀，四塊暫存的 LDS 由 **16,468 降至 16,340 bytes**，低於 16 KiB 分配邊界，編譯器估算可駐留的 wave 由 **6 升至 8 waves/SIMD**。16,384 列同 GCD 的算子耗時由未修剪的 **5.560 降至 5.309 ms**。繼續比較四種 LDS 大小與暫存器組合，最快用三塊 LDS，16,384／8,192 列分別為 **5.275／2.651 ms**。同輪原有融合對照為 **5.279／2.655 ms**，兩種尺寸都約差 **4 µs**。[LDS 程式](../results/diamondhill-perf/vocab_lds_ce.hip) · [同輪融合參照](../results/diamondhill-perf/rocm/parity-packed-gqa-forward/vocab-cache-layout-summary.json)

一般與尖峰 logits、忽略標籤、詞表邊界，以及深／淺路徑的訓練係數，皆逐位元核對 loss、逐列統計和完整 BF16 梯度。所有候選也通過原地寫回檢查。這次量測範圍為 8,192 和 16,384 列的合成算子重播。[測例及重跑入口](../results/diamondhill-perf/vocab_partial_retention_probe.py)

### 深、淺路徑的詞表投影合併

在 HIP 0／4 分別重播 49,152／32,768 列 FineWeb 微批的雙路徑詞表前反向。比較每條路徑一次投影、每對 16,384 列合併，以及把整個雙路徑合成單次投影。保留兩個反向 GEMM 的原分塊。FP32 權重梯度依照原本的短路徑再深路徑、各自倒序累加。兩個微批的全部候選皆通過逐 token loss、兩路 dX、完整 dW 的逐位元比對。[雙路徑探針](../results/diamondhill-perf/vocab_dual_projection_probe.py) · [數值與記憶體摘要](../results/diamondhill-perf/rocm/parity-packed-gqa-forward/vocab-dual-projection-summary.json)

49,152 列的基準耗時 **216.844 ms**，每條路徑一次投影為 **216.110 ms**（快 **0.34%**、多 **3.07 GiB**），整個雙路徑合併為 **216.453 ms**（快 **0.18%**、多 **7.81 GiB**）。32,768 列的基準 **144.453 ms**，整個雙路徑合併為 **144.152 ms**（快 **0.21%**、多 **4.70 GiB**）。顯存為隔離詞表運算的峰值配置差，計時包含打包與保留梯度。以每步十個 49,152 列和一個 32,768 列換算，每條路徑一次投影約可省 **7.6 ms／更新**。[頭部算子成對讀數](../results/diamondhill-perf/rocm/parity-packed-gqa-forward/vocab-dual-projection-summary.json)

在 HIP 2／6 另對 32,768、49,152、65,536、98,304 列各量 48 個 hipBLASLt 解法，回放最快的六個並與原分塊比較完整 BF16 詞表。通過逐位元比對的最快解法，較單次大投影預設各快 **0.03%、0.22%、0.16%、0.30%**。這組是單獨的前向 GEMM，比較範圍和上面的雙路徑完整頭部分開。[投影解法重播](../results/diamondhill-perf/vocab_wide_projection_tune.py) · [同形狀讀數](../results/diamondhill-perf/rocm/parity-packed-gqa-forward/vocab-dual-projection-summary.json)

在 HIP 6 以兩塊 logits 暫存區將詞表權重梯度 GEMM 搬到第二條 stream，分別先提交輸入梯度與權重梯度。49,152／32,768 列的同卡基準為 **216.008／143.751 ms**，兩種提交順序均慢 **1.78%–2.16%**，峰值配置多 **1.46–1.54 GiB**。單 stream 讓輸入梯度 GEMM 直接寫到輸出張量，只快 **0.14%–0.17%**，按原批次組成約省 **3.8 ms／更新**。兩種微批的所有候選均保留逐 token loss、完整輸入梯度與權重梯度的位元值。量測採合成輸入及正式詞表形狀，候選留在探針。[同卡原始讀數](../results/diamondhill-perf/rocm/parity-packed-gqa-forward/vocab-weight-overlap-summary.json) · [重跑入口](../results/diamondhill-perf/vocab_dual_projection_probe.py)

在目前的副串流配方，讓深淺兩路及各微批共用一份 BF16 詞表權重及單一 logits 暫存。每次更新權重轉型由 **22 次降至 1 次**，以 `zero_grad` 標記刷新，更新前核對新權重已載入。HIP 4 六步反序配對各取後四步，吞吐為 **46,513 → 46,567（+0.12%）** 和 **46,517 → 46,555（+0.08%）**，峰值配置均約 **47.54 GiB**。[緩衝重用配對](../results/diamondhill-perf/rocm/parity-ffn-deferred-weight/training/reader-kv/vocab-staged-hip4.json)

HIP 6 獨立測試省去三個預先縮放的梯度張量再乘以 1，先在裝置上確認反向上游係數等於預先計入的微批比例。六步反序配對為 **46,612 → 46,647（+0.08%）** 和 **46,606 → 46,704（+0.21%）**，每個候選臂確認 **66** 次比例相等。CPU 小測也核對兩個微批比例，並確認錯誤比例會報錯。兩項改動的首步完整梯度、權重與 AdamW 動量雜湊、所有訓練與留出指標均逐位元一致。[單位縮放配對](../results/diamondhill-perf/rocm/parity-ffn-deferred-weight/training/reader-kv/vocab-unit-scale-hip6.json) · [訓練探針](../results/diamondhill-perf/vocab_storage_train_probe.py)

在 HIP 6 合用兩項詞表改動，16 步反序配對各取後 12 步，為 **46,731 → 46,713（−0.04%）** 和 **46,423 → 46,705 tokens/s（+0.61%）**。兩個候選臂均有 **16 次**權重刷新、**352 次**快取使用、**176 次**比例檢查，logits 緩衝各只配置一次。兩個基線臂相差 **0.66%**，首步完整狀態、16 步訓練和兩次留出評估一致。合用結果仍在基線波動範圍內。[16 步配對](../results/diamondhill-perf/rocm/parity-ffn-deferred-weight/training/reader-kv/vocab-combined-16-hip6.json)

HIP 4 另在同一副串流基準只替換四倍展開的融合交叉熵。六步反序配對為 **46,560 → 46,612（+0.11%）** 和 **46,342 → 46,544 tokens/s（+0.43%）**。兩候選均分派 **384 次**融合核心，首步完整梯度、權重、AdamW 動量雜湊及全部訓練和留出指標一致，峰值配置均約 **47.54 GiB**。兩個基線讀數相差約 **0.47%**，保留為候選。[融合核心短測](../results/diamondhill-perf/rocm/parity-ffn-deferred-weight/training/reader-kv/vocab-ce4-hip4.json)

同卡四臂各跑 16 步，取後 12 步，兩對各為 **46,494 → 46,612（+0.25%）** 和 **46,548 → 46,628 tokens/s（+0.17%）**。平均約省 **24 ms／更新**，兩個基線讀數相差 **0.12%**。每候選臂使用 **1,024 次**融合核心。四臂的首步完整狀態雜湊、逐步訓練和留出評估逐位元一致，峰值配置仍約 **47.54 GiB**。這組確立同卡的小幅收益，跨硬體主對照仍採既有 32 步配方。[融合核心長測](../results/diamondhill-perf/rocm/parity-ffn-deferred-weight/training/reader-kv/vocab-ce4-16-hip4.json)

在 HIP 2 保留四倍展開的交叉熵，另加入詞表權重暫存、logits 緩衝重用與梯度單位縮放。每臂取後 12 個更新，兩次配對為 **46,910 → 46,930（+0.04%）** 和 **46,944 → 46,930 tokens/s（−0.03%）**，兩個對照相差 **0.07%**。兩次都通過完整首步雜湊、逐步指標與留出評估的逐位元檢查。沿用原四倍展開配方。[合併對照](../results/diamondhill-perf/rocm/parity-ffn-deferred-weight/training/reader-kv/vocab-ce4-staged-16-hip2.json)

在 HIP 2 用原共享 KV 副串流配方單獨測四倍展開，每臂 32 個更新，取暖機後 24 步。兩次反序配對為 **46,629 → 46,698（+0.15%）** 和 **46,631 → 46,723 tokens/s（+0.20%）**。首步完整梯度、參數、AdamW 狀態、所有訓練讀數與留出評估逐位元一致。峰值配置約 **47.54 GiB**。[32 步反序配對](../results/diamondhill-perf/rocm/parity-ffn-deferred-weight/training/reader-kv/vocab-ce4-matched-long-hip2.json)

另將深路徑最後一或兩塊詞表權重梯度延到主幹反向開始時，維持原 BF16 GEMM 尺寸與 FP32 累加順序，到綁定詞嵌入收到梯度時合流。在 HIP 6 以 32,768 與 49,152 列連續測兩個微批。兩種配置的 deep／short 逐 token loss，以及各次累加後的完整詞嵌入梯度，均與原版逐位元一致。首輪整步候選因替換類別未暴露詞表常數，在訓練前退出，改為繼承原類別後重跑。HIP 0／2 的正式反序配對分別測延後一塊及兩塊。[候選程式](../results/diamondhill-perf/vocab_deferred_weight_train_probe.py) · [配對入口](../results/diamondhill-perf/rocm/parity-packed-gqa-forward/screen.sh)

兩顆 GCD 的反序配對皆取六個更新中的後四步。HIP 0 延後一塊為 **46,536 → 46,591（+0.12%）** 和 **46,391 → 46,612 tokens/s（+0.48%）**，峰值配置約 **47.54 GiB**。HIP 2 延後兩塊為 **46,708 → 46,715（+0.02%）** 和 **46,936 → 46,813（−0.26%）**，峰值配置增加約 **1.49 GiB**。首步全量梯度、權重、AdamW 狀態與訓練及留出讀數均逐位元一致，兩候選每臂分別延後 **66／132 次**詞表 GEMM。一塊候選進入種子 211 的 16 步反序複驗。[HIP 0](../results/diamondhill-perf/rocm/parity-ffn-deferred-weight/training/reader-kv/vocab-deferred-weight-hip0.json) · [HIP 2](../results/diamondhill-perf/rocm/parity-ffn-deferred-weight/training/reader-kv/vocab-deferred-weight-hip2.json)

在 HIP 0 換種子 211，各臂取 16 步中的後 12 步。延後一塊的兩次配對為 **46,610 → 46,636（+0.06%）** 及 **46,568 → 46,645 tokens/s（+0.17%）**，峰值配置約 **47.54 GiB**。首步完整狀態、逐步訓練和留出評估均逐位元一致。此複驗的約 **13 ms／更新**收益保留在候選配方。[種子 211 完整反序配對](../results/diamondhill-perf/rocm/parity-ffn-deferred-weight/training/reader-kv/vocab-deferred-weight-long-seed211-hip0.json)

同一 HIP 2 以種子 379 各做 32 步反序複驗，取後 24 步。延後一塊的兩次配對為 **46,765.9 → 46,786.3（+0.044%）** 與 **46,822.0 → 46,827.4 tokens/s（+0.011%）**。首步完整梯度、更新前後權重、AdamW 動量、逐步指標及留出讀數逐位元一致。兩個基線相差 **0.12%**，候選多用約 **8 MiB** 配置顯存。維持原排程的基線均值為 **46,793.95 tokens/s**，達相同工作量 4090 的 **94.47%**，每更新差 **0.620 秒**。[詞表 32 步配對](../results/diamondhill-perf/rocm/parity-ffn-deferred-weight/training/reader-kv/vocab-deferred-weight-matched-hip2.json)

另在深路徑 Reader 結束時，用副串流先算一塊詞表的 CE、dX 與 BF16 dW，主串流同時執行短路徑 Reader。短路徑的詞表緩衝和 FP32 dW 加總依原順序執行。HIP 6 的 32,768／49,152 列連續微批重播中，兩路逐 token loss、綁定詞嵌入及末層 RMSNorm 累積梯度均逐位元一致。完整 36 層配對另外檢查全量梯度、AdamW 狀態及吞吐。[重疊候選](../results/diamondhill-perf/vocab_early_deep_train_probe.py)

完整配對在 HIP 4 每臂跑八步，取後五步。兩次為 **46,709 → 46,496（−0.46%）** 和 **46,662 → 46,526 tokens/s（−0.29%）**，峰值配置多約 **0.23 GiB**。每候選臂提前 **88 塊**，首步完整梯度、權重與 AdamW 狀態、逐步訓練及留出結果逐位元一致。詞表前向沿用原排程。[HIP 4 反序配對](../results/diamondhill-perf/rocm/parity-ffn-deferred-weight/training/reader-kv/vocab-early-deep-hip4.json)

### 編譯器暫存重用

HIP 6 配對只恢復前向圖的暫存重用與原地運算，反向保留副串流所需的暫存隔離。候選記錄了 **20** 次前向圖與 **11** 次反向圖的編譯。每臂八步取後五步，吞吐為 **46,644 → 46,467 tokens/s（−0.38%）**，峰值配置為 **47.535 → 47.532 GiB**。首步完整梯度、權重、AdamW 動量雜湊及全部訓練和留出指標逐位元一致。配對報告漏讀新增的編譯計數，原始作業完成兩臂後停止。修正後由原始日誌重建一對稽核結果。[配對稽核](../results/diamondhill-perf/rocm/parity-ffn-deferred-weight/training/reader-kv/forward-reuse-hip6.json) · [實驗入口](../results/diamondhill-perf/ffn_accumulate_train_probe.py)

另在反向圖恢復一般暫存重用，並在 11 次反向編譯中保護共 **240** 項 opaque 算子的輸入、輸出及關聯儲存區。原地覆寫仍停用。CPU 小測核對多層 view 的儲存保護及編譯後梯度。HIP 6 的兩次相鄰配對為 **46,484 → 46,490（+0.01%）** 和 **46,591 → 46,488 tokens/s（−0.22%）**，每臂取五步。四臂的首步完整梯度、參數、AdamW 狀態及全部訓練和留出讀數逐位元一致，峰值配置約 **47.53–47.54 GiB**。吞吐差落在兩臂基線的 **0.23%** 波動內，調優配方沿用暫存隔離。[反向重用配對](../results/diamondhill-perf/rocm/parity-ffn-deferred-weight/training/reader-kv/guarded-reuse-hip6.json)

### 注意力反向的 128-key 分塊

擴大單次 dK／dV 的 key tile，讓更多 key 共用同一次 Q 與上游梯度載入。128 欄跨兩個因果對角區域。先更新左半的第一個完整 query 區塊、走共同迴圈，最後各自更新對角區塊，保留邏輯上的逐區塊累加順序。64 欄轉置累加器的兩個微批在隨機、尖峰與帶正負零的梯度上逐位元一致。32／48 列的同卡時間為 **1.457 → 1.480／2.218 → 2.217 ms**。128 欄最快為 **2.274／3.257 ms**，兩種微批仍有少量 BF16 位元差異。[算子重播](../results/diamondhill-perf/attention_kv_wide_key_probe.py) · [完整掃描](../results/diamondhill-perf/rocm/parity-packed-gqa-forward/attention-wide-key-summary.json)

在同一 HIP 0、48 列、四趟硬體計數，各取第 2–4 次 dispatch 的中位數。從原 32 欄換到最快的 128 欄布局，BF16 MFMA 由 **10.03 增至 11.50 百萬條**，每 lane scratch 由 **0 增至 284 bytes**。L2 命中率 **86.0% → 44.9%**，外部讀取約 **358 → 880 MiB**。每 SIMD 的 MFMA 忙碌週期占核心活動週期比例為 **49.3% → 35.9%**。新增 scratch 流量和額外的邊界計算都反映在計數上。最初把讀寫計數排在同一趟時，硬體拒絕該組合。分趟後取得完整資料。[計數器與原始 CSV](../results/diamondhill-perf/rocm/parity-packed-gqa-forward/attention-wide-key-summary.json)

### 固定 32-key 的 MFMA 順序與累加器布局

維持每個 dK、dV 張量的 FP32 累加順序，調換相互獨立的矩陣乘法，並掃描 wave 數及 dP 的矩陣方向。兩個微批各量 **38 組**，各有 **22 組**逐位元一致。32 列把同一 query tile 的 dK 排在 dV 前，耗時由 **1.459 降到 1.443 ms**，編譯器回報的 VGPR 由 **256 降至 226**，spill 由 **3 降至 0**。48 列最佳精確配置使用原本的計算順序，為 **2.219／2.222 ms**。兩個微批的最快單 wave 候選仍有溢出及位元差異，耗時 **3.582／3.019 ms**。[排程探針](../results/diamondhill-perf/attention_kv_issue_probe.py) · [同 GCD 對照](../results/diamondhill-perf/rocm/parity-packed-gqa-forward/attention-kv-issue-summary.json)

兩個微批另外各量 **24 組**只轉置其中一種累加器的配置。最佳精確結果只轉置 dK，32／48 列為 **1.459 → 1.469／2.200 → 2.223 ms**。48 列 AMDGCN 靜態 LDS 讀寫指令由 **164 降至 144**，此數為編譯產物中的指令數。所有最快精確候選也通過尖峰與帶正負零梯度的檢查。第一輪轉置 dV 的程式在 Triton 編譯時失敗，改為單一回傳點後兩組完整掃描均完成。[獨立布局與驗證結果](../results/diamondhill-perf/rocm/parity-packed-gqa-forward/attention-kv-issue-summary.json)

使用非零共享 KV 緩衝，讓融合後的 dK/dV 在副串流與兩個實際形狀的 FFN 輸入梯度 GEMM 同時提交。在 32／48 列分別掃描 20／19 個配置，其中 16／15 個通過完整 BF16 梯度位元核對。把兩種微批的同卡基準取首尾均值，dK/dV 單獨為 **1.478／2.225 ms**，兩個 GEMM 為 **2.508／3.858 ms**，同時提交的端到端時間為 **4.142／6.080 ms**。反序複測中，32 列最佳候選快 **0.84%／0.19%**，48 列的對應候選慢 **0.92%／0.46%**。此測試使用合成張量，時間含兩條串流的等待。[掃描與反序結果](../results/diamondhill-perf/rocm/parity-packed-gqa-forward/attention-kv-concurrent-summary.json) · [重跑入口](../results/diamondhill-perf/attention_kv_concurrent_probe.py)

### Q 與上游梯度的 MFMA 實體布局

把每個 64×64 的 Q 與 dO tile 按 MFMA lane 和四個 BF16 一組重排。分別測分數矩陣輸入、梯度矩陣輸入及兩種布局合用。第一輪由 dot operand 直接讀，48 列最快逐位元一致配置的 dK／dV 核心為 **4.805 ms**。改用明確的 64 位元載入後，最快精確配置的核心為 **2.292 ms**，同輪原版為 **2.220 ms**。該配置的 LDS 由原版 **8 降至 4 KiB**，編譯結果回報 **168 個 VGPR、0 spill**。64 位元版本的全部測例在兩個微批皆逐位元一致。[實體布局程式](../results/diamondhill-perf/attention_gluon_kv_probe.py) · [重播及指令統計](../results/diamondhill-perf/rocm/parity-packed-gqa-forward/attention-kv-operand-pack-summary.json)

把重排計入後，最佳配置只保留梯度乘法的布局。完整反向包括 delta、原 dQ 與 dK／dV，32 列由 **2.299 增至 2.881 ms**，48 列由 **3.482 增至 4.121 ms**。兩種微批的候選也通過尖峰和帶正負零梯度的檢查。這批全為合成張量重播。[完整反向時間](../results/diamondhill-perf/rocm/parity-packed-gqa-forward/attention-kv-operand-pack-summary.json) · [重跑入口](../results/diamondhill-perf/attention_kv_operand_pack_probe.py)

將 dK 與 dV 分成兩個核心，各自重算 QK，兩者保留原查詢頭及分塊累加順序。以本機 Triton 離線編譯 gfx90a 目標，B32／B48 皆有零 VGPR spill 的配置。在同為兩個 wave、`waves_per_eu=2` 時，B32 的 VGPR 由 **256** 降至 dK／dV 的 **198／152**，B48 由 **240** 降至 **182／148**。實際時間仍取決於重算與分派成本，兩個微批另以 DiamondHill 同卡反序重播衡量。[離線編譯讀數](../results/diamondhill-perf/rocm/parity-packed-gqa-forward/attention-kv-separate-offline.json) · [重播程式](../results/diamondhill-perf/attention_kv_separate_probe.py)

在 HIP 0 反序重播，32／48 列各八種獨立核心配置，初次寫回和非零緩衝的三次累加均逐位元相同。按兩個反序讀數取均值，拆分後 32 列由 **1.486 增至 1.904 ms**，48 列由 **2.227 增至 2.533 ms**。以這兩個工作量而言，重算分數的配方慢 **28.1%／13.8%**。[32,768 列](../results/diamondhill-perf/rocm/parity-packed-gqa-forward/attention-kv-separate-32768.json) · [49,152 列](../results/diamondhill-perf/rocm/parity-packed-gqa-forward/attention-kv-separate-49152.json)

### 殘差 RMSNorm 輸入梯度的工作群組

在 HIP 2 的完整更新時間線，合併殘差的 RMSNorm 輸入梯度共 **352 次、301.03 ms**，這些執行區間全與副串流 GEMM 重疊。將每組一列的 Inductor 核心與每組多列的 Gluon 核心在 HIP 4 反序比較，各 wave 保有一列的歸約。最佳逐位元相同配置在 32,768 列為 **221.0 → 222.4 µs**，49,152 列為 **333.9 → 330.0 µs**。兩個形狀均通過相消與帶符號零的檢查。這輪單算子沒有與 GEMM 同時執行。[32,768 列](../results/diamondhill-perf/rocm/parity-packed-gqa-forward/rmsnorm-residual-dx-32768.json) · [49,152 列](../results/diamondhill-perf/rocm/parity-packed-gqa-forward/rmsnorm-residual-dx-49152.json) · [重播程式](../results/diamondhill-perf/rmsnorm_residual_dx_probe.py)

另在同一 GCD 重播兩次 FFN 輸入梯度，中間執行 RMSNorm，並在副串流跑調優過的 Gate/Up 權重梯度及 FP32 加總。四個逐位元相同配置中，兩種微批皆略快的是每組兩列，32,768／49,152 列整段約快 **0.71%／0.19%**，其中大微批兩個相鄰配對方向不同。單次最好的 49,152 列配置約快 **0.97%**，同設定在 32,768 列約慢 **0.10%**。此輪涵蓋有競爭的局部鏈，訓練維持現有 Inductor 核心。[32,768 列並行讀數](../results/diamondhill-perf/rocm/parity-packed-gqa-forward/rmsnorm-residual-dx-concurrent-32768.json) · [49,152 列並行讀數](../results/diamondhill-perf/rocm/parity-packed-gqa-forward/rmsnorm-residual-dx-concurrent-49152.json)

### FP32 權重梯度的寫回

同一趟 36 層整步核心追蹤，**363 次 Gate/Up** 權重梯度 GEMM 共 **1,737.77 ms**，其中 **0.54 ms** 沒有主串流核心同時執行。**363 次 Down** 權重梯度 GEMM 共 **1,039.09 ms**，其中 **172.17 ms** 沒有主串流核心同時執行。這些區間衡量副串流 GEMM 與主串流的重疊，整步效果另由配對量測。[區間交集與分類](../results/diamondhill-perf/rocm/parity-packed-gqa-forward/matched-ffn-weight-exposure.json)

在 HIP 0 保持 Gate/Up 的完整歸約長度，將輸出沿通道切成 2、4、8 份。49,152／32,768 列各有 **27 組**可執行候選，均出現 BF16 權重梯度位元差異。兩個最快配對均為 2 份，耗時 **4,864／3,257 μs**，同輪基準約為 **4,856／3,250 μs**。全程沿用原 Gate/Up GEMM。[49,152 列](../results/diamondhill-perf/rocm/parity-packed-gqa-forward/ffn-weight-output-split-49152.json) · [32,768 列](../results/diamondhill-perf/rocm/parity-packed-gqa-forward/ffn-weight-output-split-32768.json)

用相同切法重播 Down。49,152 列的 **27 組**候選均有位元差異，32,768 列有 **11 組**初次核對一致。後者最快的四組在更換輸入後，BF16 權重梯度和 FP32 累加仍逐位元一致。最快精確候選分兩份，兩次配對約 **1.84 → 2.52 ms**。切分增加了配對時間。[49,152 列](../results/diamondhill-perf/rocm/parity-packed-gqa-forward/ffn-weight-down-split-49152.json) · [32,768 列](../results/diamondhill-perf/rocm/parity-packed-gqa-forward/ffn-weight-down-split-32768.json)

同一份 36 層整步追蹤中，713 次 BF16 加到 FP32 的核心共 **131.04 ms**。按實際網格分開，330 次 Gate/Up 合計 **107.30 ms**，其中只有 **0.016 ms** 沒有其他 GPU 核心同時執行；330 次 Down 與 53 次詞表累加各占 **4.90／18.56 ms** 的獨立區間。Gate/Up 的時間大多和主串流的輸入梯度 GEMM 重疊，整步收益需由反序配對檢查。[整步原始追蹤](../results/diamondhill-perf/rocm/parity-packed-gqa-forward/matched-hip2-kernels.csv.gz)

對三個實際形狀各掃 24 組工作群組與快取配置，輪換三個輸入與目的緩衝，核對依序累加的完整 FP32 位元，包括正負零、相消與大有限值。單獨重播 Gate/Up 約 **33.78 → 27.35 µs**，詞表 **341.86 → 299.43 µs**，Down 最快候選約 **19.30 µs**，高於 ATen 的 **18.31 µs**。整步候選只切換 Gate/Up 與詞表兩處。[FFN 算子](../results/diamondhill-perf/rocm/parity-packed-gqa-forward/mixed-gradient-ffn-hip0.json) · [詞表算子](../results/diamondhill-perf/rocm/parity-packed-gqa-forward/mixed-gradient-vocabulary-hip2.json)

在 HIP 0 重播兩條串流上的 Gate/Up dX、dW 與 FP32 累加，兩種微批的 dX、dW 和累加結果均逐位元一致。32,768／49,152 列的兩次配對分別為 **−0.11%／+0.30%** 與 **+0.06%／−0.38%**。HIP 2 的整步配對保留四倍展開的交叉熵，每臂取五步，結果為 **46,910 → 46,834（−0.16%）** 與 **46,882 → 46,894 tokens/s（+0.03%）**。每候選臂驗證 **2,640** 次 Gate/Up 和 **424** 次詞表累加，首步完整狀態、逐步訓練及留出評估皆逐位元一致。單獨的算子節省未轉成穩定的整步吞吐。[32,768 列](../results/diamondhill-perf/rocm/parity-packed-gqa-forward/mixed-gradient-overlap-32768.json) · [49,152 列](../results/diamondhill-perf/rocm/parity-packed-gqa-forward/mixed-gradient-overlap-49152.json) · [整步配對](../results/diamondhill-perf/rocm/parity-ffn-deferred-weight/training/reader-kv/mixed-gradient-hip2.json)
