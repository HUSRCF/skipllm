# Qwen3.5-4B 原生自蒸餾吞吐

教師載入 `/media/PM4500/skipllm/models/Qwen3.5-4B` 的 **4,205,751,296** 個文字參數，凍結原版 32 層。動態學生從同一份文字權重起步，短路徑執行 L1–L16、L29–L32，深路徑執行全部 32 層。`static24` 保留 L1–L16、L25–L32。三種路徑沿用原生 Gated DeltaNet 和全注意力層。測速期間全程採 BF16 訓練副本與梯度歸約，ZeRO-1 分片 FP32 master 與 AdamW 動量。[學生分層](../qwen_native_skip.py) · [測速入口](../native_reader_qwen35_pilot_speed.py)

## 三路訓練

用原版教師的 Top-64 加尾桶，以 `0.30 CE + 0.70 KL(teacher || student)` 計算每條路徑的損失。總損失為 `0.50 inter + 0.35 deep + 0.15 short + 0.05 route`。提示完整走深，解答位置的深路徑目標比率為 30%。先以 `labels != -100` 取出監督位置再做投影，各 rank 依全域監督 token 數歸一化。前三組 `B2×2` 配方每步安排相同的 8,192 個輸入位置，四步暖機後量十步。計時區間共有 17,993 個監督位置，占 22.0%。詞表投影全程保留反傳所需張量。

| DiamondHill DP4 | 輸入位置/s | 監督 token/s | 每 GCD 峰值保留顯存 |
| --- | ---: | ---: | ---: |
| B2×2，三路各自投影 | 3,335 | 732 | 59.76 GiB |
| B2×2，三路合併投影 | 3,596 | 790 | 61.55 GiB |
| B2×2，合併投影＋FLA 卷積 | 4,671 | 1,026 | 61.53 GiB |
| B2×2，再打包 inter 中段 | 4,592 | 1,009 | 61.33 GiB |
| B4×1，合併投影＋FLA 卷積＋只重算中段 | 4,953 | 1,088 | 58.53 GiB |
| B2×2，合併投影＋FLA 卷積＋右側裁切 | 5,592 | 1,228 | 61.55 GiB |

合併以每路 512 個監督位置為一塊，三路最多 1,536 列。相對分開投影，吞吐增加 7.8%，首步 loss 差 `7.2e-7`，各 rank 抽樣梯度相對 L2 差為 0.96%–3.01%。B4 加 L17–L28 checkpoint 可完成相同全域輸入量的更新。微批改變了路由分組，因此此列用於速度與顯存摸底。[合併配對](../results/diamondhill-perf/rocm/qwen35-4b-self-distill/triplet-dp4/triplet/) · [打包及 checkpoint 配對](../results/diamondhill-perf/rocm/qwen35-4b-self-distill/triplet-dp4/packed/)

變長中段對同一套 FLA 卷積配方慢 1.7%。同一 Writer 狀態和路由下，4090 上其有效隱狀態相對 L2 差 1.36%，超過 `1e-5` 核對門檻。改動第一列輸入時，其餘列輸出逐位元一致。此變長入口保留作對照，基準採矩形 Gather–Scatter。[打包核對](../results/diamondhill-perf/rocm/qwen35-4b-self-distill/4090-packed-audit.json)

右側裁切按每次微批最長的有效序列向上取整至 64 的倍數。十步實際計算的輸入位置由 81,920 減至 44,288，監督位置維持 17,993，監督吞吐增加 19.9%。表中「輸入位置/s」按裁切前相同資料量計算，便於比較更新速度。終點八列開發批次的深路徑 CE 從 0.657 升至 0.707。另一次同卡配對中，FLA 卷積把未裁切吞吐從 2,866 提到 4,664 輸入位置/s。抽樣梯度出現一個 59.4% 相對 L2 差的批次。重播該批次固定路由後，差距仍為 54.8%。裁切與 FLA 卷積保留為吞吐候選。[裁切與卷積對照](../results/diamondhill-perf/rocm/qwen35-4b-self-distill/trim-dp4/) · [梯度異常重播](../results/diamondhill-perf/rocm/qwen35-4b-self-distill/route-audit/route-audit.json)

雙路 FineWeb 預檢將 ZeRO 的參數廣播從逐參數改為連續分片，DP4 從 **3,803 → 4,120 token/s**。四 rank 的首步指標、抽樣權重及梯度、FP32 master 與動量抽樣雜湊、留出評估皆一致。這是獨立於三路配方的正確性對照。[分片廣播配對](../results/diamondhill-perf/rocm/qwen35-4b-self-distill/dual-dp4/bucket/)

## 算子與 4090 等延遲點

單 GCD 上，8,192 通道、kernel 4 的變長因果卷積前反向由 PyTorch 的 **1.819 ms** 降到 FLA 卷積接 SiLU 的 **0.728 ms**。FLA 內融合 SiLU 為 **0.745 ms**，卷積權重梯度相對 L2 差約 0.37%。`[1, 8192, 32, 128]` 的 FLA DeltaNet 前反向原版約 **13.00 ms**，四組 `BV`／waves 配置均無 spill，LDS 為 24–32 KiB，最快候選 **13.13 ms**。4090 對應原版為 **5.73 ms**。[MI250 算子](../results/diamondhill-perf/rocm/qwen35-4b-self-distill/ops-mi250/mi250-operators.json) · [4090 算子](../results/diamondhill-perf/rocm/qwen35-4b-self-distill/4090-operators.json)

另一組單 GCD 重播直接將 16 個 Q/K 頭與 32 個 V 頭交給 FLA，省略 Q/K 複製，再切換為 value-first 狀態布局。整段前反向由 **13.56 → 11.71 ms**，Q/K 梯度相對 L2 差 0.34%／0.42%。接入學生的 24 層 Gated DeltaNet 後，兩組 DP4 反序配對分別由 4,660／4,663 升至 4,704／4,705 輸入位置/s，約增加 0.9%。同批抽樣梯度有一個 rank 相對 L2 差 42.1%，此入口保留作對照。[GVA 重播](../results/diamondhill-perf/rocm/qwen35-4b-self-distill/gva-mi250/gva.json) · [GDN 整步配對](../results/diamondhill-perf/rocm/qwen35-4b-self-distill/gdn-dp4/)

## 1k 監督 tok/s 的整步歸因

`B2×2` 的 1,030 監督 tok/s 對應 **4,584 輸入位置/s**。0.8B 的 17.5k 為輸入 tok/s，按輸入口徑約差 3.8 倍。4B 動態學生執行三路，0.8B 先導組執行雙路，因此這個比例只用來對齊分母。[4B 分段](../results/diamondhill-perf/rocm/qwen35-4b-self-distill/step-phases/) · [0.8B 先導](qwen35-reader-pilot.md#dp4-配方與啟動)

| DP4 設定 | 輸入位置/s | 監督 tok/s | 每步延遲 | ZeRO 廣播 | 詞表前向與 loss |
| --- | ---: | ---: | ---: | ---: | ---: |
| B2×2，FLA 卷積 | 4,584 | 1,030 | 1,787 ms | 115 ms | 41 ms |
| B2×8，FLA 卷積 | 5,471 | 1,191 | 5,990 ms | 115 ms | 177 ms |
| B2×2，PyTorch 卷積 | 3,766 | 846 | 2,175 ms | 116 ms | 43 ms |

分段為各 rank 的暖機後中位數再取中位數。B2×2 的 FLA 版後向約 382 ms，加最終同步的後向約 544 ms。詞表欄只計前向，投影反向包含在後向區段。由 2 提到 8 次累積後，每步的輸入量為四倍，輸入吞吐增加 19.3%。PyTorch 8,192 通道卷積使學生前向從約 336 升至 468 ms，也增加後向時間。單 GCD 核對 B2／B4、T512 的原版 FLA 前反向，各 12 個實際分派的 Triton 核心均為零 scratch，LDS 最大 48 KiB。[階段明細](../results/diamondhill-perf/rocm/qwen35-4b-self-distill/step-phases/) · [實際分派資源](../results/diamondhill-perf/rocm/qwen35-4b-self-distill/scratch-mi250/scratch.json)

診斷時，舊 SFT 入口的數學題已先做監督遮罩。FineWeb 配批對全序列算 loss，三路詞表各自投影並使用 checkpoint。當時的 SFT 使用 FP32 參數及原版 AdamW。下節記錄移植到實際 SFT 入口後的實測。[FineWeb 配批](../qwen_native_skip_sft.py#L542)

離線打分以一張 MI250 GCD 預先寫出原版 4B 的 Top-64 及尾桶。相同 DP4 三路批次為 **4,616 → 5,315 輸入位置/s**、**1,014 → 1,167 監督 tok/s**、**61.53 → 53.69 GiB**。768 列訓練題打分用時 45.1 秒。兩個重播批的教師目標及四 rank 首步指標逐位元一致，終點抽樣權重不同，八列留出 inter CE 相差 0.0048。速度表把一次性的教師打分成本獨立記錄。[離線打分與正反向](../results/diamondhill-perf/rocm/qwen35-4b-self-distill/teacher-cache-dp4/)

4090 batch 1 使用八列原版權重回放，512 個提示位置加 64 步解碼。動態路徑包含路由頭計算，按固定配額回放深淺決策。

| 路徑 | 走深步數 | 端到端中位數 |
| --- | ---: | ---: |
| `static24` | — | 1,790.2 ms |
| `full32` | — | 2,336.9 ms |
| `dyn20_32` 約 20% | 13/64 | 1,701.6 ms |
| `dyn20_32` 25% | 16/64 | 1,739.7 ms |
| `dyn20_32` 約 30% | 19/64 | 1,777.9 ms |
| `dyn20_32` 約 35% | 22/64 | 1,820.0 ms |

按同題延遲差的中位數插值，端到端等延遲點約 **30.5%**，只計解碼約 **32.1%**。這是路由預算的速度校準，正式品質比較仍需用完訓權重的實際路由重測。[逐列計時](../results/diamondhill-perf/rocm/qwen35-4b-self-distill/4090-replay.json)

## 顯存與重跑

一張 MI250 GCD 為 63.98 GiB。4.209B 動態學生的 BF16 副本及梯度、FP32 master 及 AdamW 動量、4.206B 的 BF16 教師合計 **70.6 GiB**。DP4 ZeRO-1 後，靜態張量降為每 GCD **35.3 GiB**，算子與活化值分配前約有 **28.7 GiB**。比較實測請使用表內峰值。`run.sh` 的 `triplet`、`packed`、`trim` 方案固定讀取對應 SHA-256 的數學題批次。每次只跑有限更新並輸出 JSON 及日誌。[配方腳本](../results/diamondhill-perf/rocm/qwen35-4b-self-distill/run.sh) · [原始結果](../results/diamondhill-perf/rocm/qwen35-4b-self-distill/)

## 原生 SFT 的詞表投影與 ZeRO-1

`qwen_native_skip_sft.py worker` 現支援 `dyn20_32` 與 `static24_l1_16_l25_32`。`--bf16-zero` 載入文字主幹，以 BF16 副本歸約梯度，各 rank 更新自己的 FP32 master 和 AdamW 動量，再打包廣播權重。這裡是數學解答搭配 FineWeb replay 的 SFT，使用學生深路徑當短路徑的教師。每個監督塊的深路徑 CE 與 Top-64 共用一次詞表投影；路由權重均值直接用已收齊的 KL 差計算，每個數學微批省掉第二輪長度和權重收集。[SFT 入口](../qwen_native_skip_sft.py) · [損失與路由權重](../qwen_math_cot_sft.py)

兩組反序短測均用 DP4、每步兩個 B2 數學微批加一個 B1／T1024 FineWeb 微批。兩組的逐步記錄中，loss、梯度範數和 token 計數一致，期末抽樣權重雜湊在各自的卡組內相同。吞吐分別為 2,726 → 2,944 和 2,921 → 2,796 輸入位置/s。這兩次短測的速度差方向相反。[短測配對](../results/diamondhill-perf/rocm/qwen35-4b-self-distill/sft-dp4/)

在 HIP 0–3 用同一批資料依序跑舊版、新版、新版、舊版。各臂取三步暖機後的 13 步。四臂的逐步 loss、梯度範數、token 計數及期末抽樣權重一致。兩次新版均為約 **2,152 監督 tok/s**，最後一次舊版為 **2,122 監督 tok/s**，相差 **1.4%**。新版逐步中位數是 2.80–2.81 秒，舊版為 2.86–2.96 秒。第一輪舊版另有三個 5.94–8.96 秒的慢步，該輪總吞吐為 1,566 監督 tok/s。[同卡交錯配對](../results/diamondhill-perf/rocm/qwen35-4b-self-distill/sft-abba/)

`--no-vocab-checkpoint` 保留三路詞表反向所需張量。相同數學和 FineWeb 批次的單次配對，監督吞吐為 2,178 → 2,256 tok/s、峰值保留顯存 50.15 → 52.07 GiB，期末抽樣權重相同。[詞表重算配對](../results/diamondhill-perf/rocm/qwen35-4b-self-distill/sft-vocab/)

`--checkpoint-long-middle-only` 使超過 640 個位置的動態批次只重算可跳過的中段。兩臂皆保留詞表反向張量，三步暖機後量七步。監督吞吐為 **2,232 → 2,301 tok/s**，增加 **3.1%**。同配方的輸入吞吐為 **3,044 → 3,137 位置/s**，峰值保留 **52.07 → 52.09 GiB**。兩臂的逐步 loss、梯度範數、token 計數及期末抽樣權重一致。[長序列重算配對](../results/diamondhill-perf/rocm/qwen35-4b-self-distill/sft-middle/)

重跑時使用相容的 Qwen tokenizer，以及有 `sft-data-manifest.json` 的 tokenized 目錄。`--benchmark-warmup` 從指定的暖機更新之後開始計時，輸出輸入位置及監督 token 吞吐。以下命令從已部署的程式目錄執行，假設 HIP 0–3 已確認空閒且 FLA 位於該目錄的 `PYTHONPATH`。

```bash
ROCR_VISIBLE_DEVICES=0,1,2,3 /home/pc/anaconda3/envs/gemma4-cpu/bin/python \
  -m torch.distributed.run --standalone --nproc-per-node=4 -m qwen_native_skip_sft worker \
  --model /media/PM4500/skipllm/models/Qwen3.5-4B --mode dyn20_32 \
  --data "$SKIPLLM_SFT_DATA" --out "$SKIPLLM_SFT_OUT" --bf16-zero \
  --math-micro-per-step 2 --batch-math 2 --batch-fineweb 1 \
  --max-steps 10 --benchmark-warmup 3 --no-vocab-checkpoint --checkpoint-long-middle-only
```

### Registered-v2 的 SFT 預檢

正式兩臂依序使用 HIP 0–3。每個 GCD 每步跑八個 B2 數學微批和一個 B1／T1024 FineWeb 微批，每臂兩個 epoch、492 次更新。另用 HIP 4 重播卷積差異，這兩組 GCD 位於不同的實體 MI250。

詞表預檢每路先抽取監督位置，以每路 512 列為塊。合併版每次最多投影 1,536 列。在相同暖機後的四次更新中，分路為 **2,725 輸入位置/s、1,581 監督 tok/s**，合併為 **2,558 輸入位置/s、1,484 監督 tok/s**。峰值保留顯存為 53.59 vs 53.92 GiB，逐步 CE 的最大差為 0.01111 nats。因此兩臂上線使用分路投影。[預檢紀錄](../results/diamondhill-perf/rocm/qwen35-4b-self-distill/sft-registered/)

正式 `dyn20_32` 的 492 步更新、期間開發集評估與存檔合計 **2,830.59 秒**，不計訓練前的載入和初始評估。重建的輸入工作量為 **9,954,688 位置**，以該牆鐘時間換算為 **3,517 位置/s**。終點數學深／交錯／短路徑 CE 為 **0.210762／0.244880／0.350469**，FineWeb CE 為 **2.323834**，解碼走深率為 **29.87%**。最佳步數為 492，峰值保留顯存 **55.70 GiB/GCD**。相同 GCD 組已接續啟動 `static24`。[動態組完訓紀錄](../results/diamondhill-perf/rocm/qwen35-4b-self-distill/sft-registered/dyn20_32/done.json)

同卡的 `static24` 也完成 492 步，逐筆日誌的資料計數和學習率與動態臂一致。相同牆鐘口徑合計 **1,304.39 秒**，折合 **7,632 輸入位置/s**，峰值保留 **38.97 GiB/GCD**。正式開發集數學 CE 為 **0.286092**，高於動態臂約 29.87% 走深時的交錯路徑 **0.244880**，差 **0.041212 nats**。兩臂均在第 492 步取得最佳開發集結果，終點權重的推理延遲待測。[正式 SFT 配對](../results/diamondhill-perf/rocm/qwen35-4b-self-distill/sft-registered/summary.json)

### 固定路由的卷積重播

異常批次的壓縮路徑有 218 與 176 個位置，實際中段卷積的矩形長度為 218。以原版卷積、分路投影為基準，單換合併投影的抽樣梯度相對 L2 差為 3.01%，單換 FLA 卷積為 55.28%，兩者都換為 54.78%。切出 L17 與 L29 的五次呼叫並使用相同的前向輸入和上游梯度時，隔離的輸出及輸入梯度相對 L2 差皆低於 0.000001，權重梯度差最大 0.000015。L29 三路共用權重的梯度差小於 0.000001。把上游梯度轉為連續佈局後結論相同。

另以長度 1、2、3、4、65、67 的變長批次驗證序列隔離。前向與輸入梯度逐元素一致，逐段注入上游梯度時，其他序列的輸入梯度皆為零。兩種實作的跨序列歸約順序不同，BF16 權重梯度的相對 L2 差為 0.393%。這些檢查涵蓋了已重播的中段與尾段卷積。[固定路由的卷積紀錄](../results/diamondhill-perf/rocm/qwen35-4b-self-distill/conv-audit/fixed-route.json)

固定教師的卷積實作後，僅替換學生 Writer、中段或尾段，抽樣梯度差分別為 **57.35%、3.33%、1.37%**。學生全路徑取 FLA 前向值和原版卷積反向時，差值為 **56.14%**。保留原版前向、使用 FLA 反向圖時，loss 等於參照值，梯度差降為 **0.68%**。在這個異常批次上，差異主要跟隨 Writer 的前向值。[逐段及前反向對照](../results/diamondhill-perf/rocm/qwen35-4b-self-distill/conv-audit/localize.json)

以原版 BF16 卷積前向及 SiLU，搭配 FLA 的線性卷積反向，六次交錯重播的前反向中位數為 **829.3 → 780.2 ms（1.063×）**。每次 loss 與參照完全一致，抽樣梯度相對 L2 差為 0.70%。此量測固定路由，僅含單 GCD 的正反向。[單 GCD 交錯重播](../results/diamondhill-perf/rocm/qwen35-4b-self-distill/conv-audit/hybrid.json)

正式 SFT 佔用 HIP 0–3 時，HIP 4–7 以原版、混合、混合、原版的順序各跑八次更新。每次更新含八個 B2 數學微批和一個 B1／T1024 FineWeb 微批，前三步暖機。兩組相鄰對照的輸入吞吐為 **2,719 → 2,994** 及 **3,288 → 3,658 位置/s**，分別提升 **10.1% 與 11.3%**。峰值保留顯存約 53.6 GiB。兩組對照的首步 CE 相同，後續數學交錯路徑 CE 的最大差為 0.01143 nats，期末抽樣權重雜湊不同。[DP4 同卡反序對照](../results/diamondhill-perf/rocm/qwen35-4b-self-distill/conv-sft-dp4/summary.json)

`sft-pair.sh 4,5,6,7 conv-hybrid-subval` 以完整 Registered-v2 資料順序各跑 256 步，涵蓋第 200 步後開始混用路由頭決定走深 token 的階段。使用 `--benchmark-eval` 在計時區間前後評估 300 筆數學題及 32 列 FineWeb，丟棄前 25 步的計時，兩臂的 cosine 學習率均按 256 步排程。[配對入口](../results/diamondhill-perf/rocm/qwen35-4b-self-distill/sft-pair.sh)

兩臂第 26–256 步的 **4,671,744 輸入位置、2,705,975 監督 token** 都已用資料排程獨立重建。混合卷積用時 **1,198.79 秒**，原版為 **1,267.04 秒**，整步吞吐由 **3,687 提升到 3,897 輸入位置/s（+5.69%）**。監督吞吐由 **2,136 提升到 2,257 tok/s**。峰值保留顯存為 **55.33 → 55.28 GiB/GCD**。混合臂的終點數學深／交錯路徑 CE 分別變動 **−0.001670／+0.001881 nats**，FineWeb CE 變動 **−0.000429 nats**。訓練配方和初始開發集數值相同，期末抽樣權重雜湊有差。[同卡長測與計時稽核](../results/diamondhill-perf/rocm/qwen35-4b-self-distill/conv-subval-dp4/summary.json)

正式 SFT 入口可用 `--bf16-zero --fla-conv-backward` 啟用這條卷積路徑。CPU 核對選項解析、BF16 前向以及用 PyTorch 代入梯度核心時的呼叫介面。實機收益來自同一個 PyTorch 前向與 FLA 線性反向組合的上述配對。[SFT 入口](../qwen_native_skip_sft.py) · [卷積實作](../native_reader_qwen35_pilot.py)

在另一組 HIP 0–3 跑正常 SFT 命令，兩臂只切換 `--fla-conv-backward`，八步取暖機後五步。在相同 102,016 個輸入位置上，吞吐由 **3,243 提升至 3,638 位置/s（+12.19%）**，期末抽樣權重有差。較長的 256 步配對用於估計持續吞吐。[正式選項的實機短測](../results/diamondhill-perf/rocm/qwen35-4b-self-distill/fla-conv-cli-dp4/summary.json)

### 重用選路的詞表投影

`--reuse-oracle-kl` 讓尚在用教師 KL 選路的批次直接讀取深／淺路徑的訓練 KL，因此可省去用解碼位置重算的兩組詞表投影。CPU 小模型的 oracle 路徑把前向線性運算呼叫從 16 次減至 10 次，選路遮罩、loss 及路由 loss 均一致，最大梯度絕對差為 `4.77e-7`。同時核對了詞表 checkpoint、沒有解碼位置及線上路由三種情況。[SFT 入口](../qwen_native_skip_sft.py) · [同卡配對入口](../results/diamondhill-perf/rocm/qwen35-4b-self-distill/sft-pair.sh)

卷積配對釋放 GCD 後，`oracle-kl-audit` 先在一顆 GCD 以相同深／淺 BF16 特徵比對第一個正式更新的 32 個數學微批和四列 FineWeb 遮罩。接著 `oracle-kl` 以 HIP 4–7 依序跑原版、重用、重用、原版，各 12 步並排除前三步暖機。兩次啟動都重新檢查 GCD 使用狀況。[遮罩稽核程式](../results/diamondhill-perf/rocm/qwen35-4b-self-distill/oracle-kl-audit.py) · [接續腳本](../results/diamondhill-perf/rocm/qwen35-4b-self-distill/run-oracle-after-conv.sh)

BF16 稽核的 36 個微批合計 **12,378 個解碼位置**，重用前後的走深遮罩逐元素一致。四臂整步配對分別為 **3,350 → 3,341** 及 **3,347 → 3,375 輸入位置/s**（**−0.26%／+0.83%**）。兩次比較的峰值保留顯存都少 0.16 GiB，訓練交錯 CE 最大差 0.00863 nats，抽樣期末權重雜湊有差。此工作量上的速度收益未穩定重現，保留為實驗選項。[BF16 遮罩稽核](../results/diamondhill-perf/rocm/qwen35-4b-self-distill/oracle-kl-dp4/oracle-kl-audit.json) · [四臂整步結果](../results/diamondhill-perf/rocm/qwen35-4b-self-distill/oracle-kl-dp4/summary.json)

### 正式批次的計數與對齊

從 Registered-v2 的種子及資料順序重建 492 步，累計 **9,954,688** 個輸入位置，每步的第 10／50／90 百分位為 **18,176／20,096／22,528**。重建的監督 token 數與當時已寫出的 22 個正式日誌點一致。數學對齊由 64 改成 32，輸入位置降至 **9,445,824（少 5.11%）**，數學長度種類由 9 增至 18。以實際的 15,744 個 rank 微批核對，移除的 508,864 個位置皆為右側 padding，其餘 token、標籤及 prompt mask 逐元素一致。GPU 需另量固定監督 token 數的步時及 CE，才能判定形狀變化的收益。候選入口為 `math-padding`。[資料重建與稽核紀錄](../results/diamondhill-perf/rocm/qwen35-4b-self-distill/workload/)

HIP 4–7 用同一批 18 個 Registered-v2 更新反序配對 64／32 對齊，四臂均預建索引並停用長序列中段重算。計時的 16 個更新固定 **218,647 個監督 token**，實際輸入位置由 **363,648 降至 346,176（少 4.8%）**，兩次配對按相同監督工作量計只快 **0.07%／0.56%**，對照步時波動 **0.54%**。峰值保留顯存由 **56.82 降至 56.57 GiB/GCD**。初始評估相同，終點數學交錯 CE 增 **0.00121 nats**，終點抽樣權重雜湊不同。保留 64 對齊。[四臂原始數據與共同批次](../results/diamondhill-perf/rocm/qwen35-4b-self-distill/sft-profile/math-padding-stress/summary.json)

`--precompute-batch-counts` 直接從共用排程求解碼與監督標籤數。動態 DP4 每次更新少八次路由計數 all-gather 和一次監督計數 all-reduce。所有 **3,936 個**全域數學微批皆與實際標籤遮罩吻合。CPU 四 rank Gloo 的不等長、個別空 rank、全空三組重播，路由 loss 與梯度均逐位元一致。候選入口為 `batch-counts`。[重跑配方](../results/diamondhill-perf/rocm/qwen35-4b-self-distill/sft-pair.sh)

第 31–150 步的跨卡長跑觀察，正式組和混合卷積組處理相同的 **2,434,560** 個輸入位置，分別為 **3,609** 和 **3,858 位置/s**。觀測區間位於暖機之後、首輪中點開發集評估之前。兩組使用不一樣的 GCD 組及學習率排程，核准混合卷積仍以 HIP 4–7 的同卡 256 步配對為準。[逐段步時](../results/diamondhill-perf/rocm/qwen35-4b-self-distill/workload/qwen35-4b-conv-long-progress-20261203t175210z/comparison.json)

在同一次更新內依長度配對兩個數學微批。每 rank 合併後最多 1,024 個位置時，492 步內可合併 **1,325 對**，數學微批由 3,936 降至 2,611，整輪輸入位置增加 **1.65%**。單 GCD 的 Writer 正反向重播使用實際輸入及固定的合成上游梯度，192＋256 及 256＋256 的中位數分別為 **233.93 → 198.93 ms**、**248.96 → 200.03 ms**。抽樣梯度相對 L2 差為 **10.63%／7.88%**。相同長度案例也有差異，已另啟動同輸入逐層及切回原尺寸線性投影的診斷。[配對工作量](../results/diamondhill-perf/rocm/qwen35-4b-self-distill/workload/qwen35-4b-sft-work-20261203t174542z/pair-work.json) · [Writer 正反向讀數](../results/diamondhill-perf/rocm/qwen35-4b-self-distill/shape-counts-dp4/writer-batching.json)

逐層重播發現，等長案例的差異從第一層即出現。將 Writer 的線性投影切回各自的 B2 和原始序列長度後，等長與不等長案例的有效輸出都逐元素一致，抽樣梯度差分別降至 **0.193%／0.084%**，Writer 正反向速度比分別為 **1.063×／1.005×**。1,024 位置上限下，所有 rank 同時等長的配對有 **1,010 對**。[投影切回診斷](../results/diamondhill-perf/rocm/qwen35-4b-self-distill/workload/qwen35-4b-writer-mixed-20261203t183856z/writer-localize.json) · [等長配對數](../results/diamondhill-perf/rocm/qwen35-4b-self-distill/workload/qwen35-4b-sft-work-20261203t174542z/equal-pair-work.json)

`--pair-equal-writer` 在同一更新內合併所有 rank 同時等長的微批。Writer 的線性投影保持原微批形狀，兩次 Reader、路由標籤及 loss 歸一化維持各自分組。先各自反傳並釋放 Reader 的圖，再把兩個上游梯度合給同一個 Writer。線上路由的隨機噪音依原微批順序預取。CPU 小模型上的 oracle 及線上路由遮罩、RNG 狀態均一致，最大梯度絕對差 `5.96e-8`。[SFT 入口](../qwen_native_skip_sft.py) · [Writer 實作](../qwen_native_skip.py)

HIP 4–7 的線上路由短測各跑六步，取暖機後四步，合併臂在計時區間用了九對 Writer 批次。相同 **79,104 輸入位置、46,524 監督 token** 的整步吞吐由 **3,643 → 3,713 位置/s（+1.92%）**。首步各路 CE 相同，六步內交錯 CE 最大差 **0.00932 nats**，期末抽樣權重雜湊有差。另啟動 64 步開發集配對，第 32 步後混用線上路由。[線上路由短測](../results/diamondhill-perf/rocm/qwen35-4b-self-distill/paired-writer/online/)

HIP 0–3 的 oracle 路由反序配對各跑 12 步，取後九步。每臂均有 **186,496 輸入位置、110,270 監督 token**，合併臂各用了 19 對 Writer 批次。整步吞吐分別為 **3,678 → 3,720（+1.15%）** 和 **3,665 → 3,691 位置/s（+0.69%）**，峰值保留顯存皆為 **53.50 GiB/GCD**。首步各路 CE 相同，訓練交錯 CE 最大差 **0.01010 nats**，兩個配方各自重現了期末抽樣權重雜湊，配方之間有差。[同卡反序配對](../results/diamondhill-perf/rocm/qwen35-4b-self-distill/paired-writer/offline/summary.json)

HIP 4–7 的 64 步配對也已完成，暖機後 56 步共有 **1,133,568 輸入位置、655,241 監督 token**。吞吐從 **3,880 升到 3,917 位置/s（+0.93%）**，峰值保留顯存約 **55.28 GiB/GCD**。兩臂的初始開發集讀數一致。第 64 步合併臂的數學交錯 CE 由 **0.400001 降至 0.393735**，FineWeb CE 由 **2.262081 升至 2.263977**，期末抽樣權重雜湊有差。第 32 步後混用線上路由，這是單次 64 步的品質配對。[留出評估與配方稽核](../results/diamondhill-perf/rocm/qwen35-4b-self-distill/paired-writer/subval64/summary.json)

KL 重用作業結束後，先在 HIP 4 跑 Writer 正反向，再用 HIP 4–7 依序跑原版、32 對齊、預算計數、預算計數、32 對齊、原版。各臂 12 步、前三步暖機。這組只以監督 token 數或更新數比較 32 對齊的吞吐，實際輸入位置另外記錄。兩個階段各自檢查空閒 GCD。[接續腳本](../results/diamondhill-perf/rocm/qwen35-4b-self-distill/run-after-oracle.sh)

兩次計數預算的監督吞吐分別增加 **0.32%／0.14%**，逐步 loss、梯度範數及期末抽樣權重逐位元相同。每次 32 對齊測試少 **5.01%** 的輸入位置，但監督吞吐分別變動 **−5.84%／+0.16%**，期末抽樣權重有差。32 對齊在本配對中沒有穩定的整步收益，使用 64-token 核心時，每列所需的 chunk 數也與 64 對齊相同。[六臂整步資料](../results/diamondhill-perf/rocm/qwen35-4b-self-distill/shape-counts-dp4/summary.json)

Registered-v2 的 15,744 個數學 rank 微批中，B2／T192、T256、T320 各有 **6,128、5,361、2,251** 個，共占 **87.3%**。`operators.py --gdn-sft` 用這三個形狀及 B1／T1024 重播 32 個 value head 的 BF16 DeltaNet，比對 64、32、16 三種 chunk 長度的完整前反向與梯度。配方在正式 SFT 結束後檢查原 DP4 卡組是否空閒，取其中一顆並使用獨立 Triton 快取。B1／T8192 作為長序列參照。[算子重播程式](../results/diamondhill-perf/rocm/qwen35-4b-self-distill/operators.py)

在同一 GCD 先暖機再交錯重播六次，各形狀以相鄰的 chunk 64 計時為基準。chunk 32 的配對中位速度比依序為 **0.967×、0.941×、0.959×、0.932×**，chunk 16 則為 **0.969×、0.935×、0.932×、0.791×**。短 chunk 的輸出或梯度相對 L2 差最高約 **0.49%**。[交錯重播數據](../results/diamondhill-perf/rocm/qwen35-4b-self-distill/workload/qwen35-4b-gdn-sft-repeat-20261203t184048z/gdn-sft.json)

### Registered-v2 單 GCD 前反向

HIP 4–7 跑 64 步 SFT 配對期間，在 HIP 0 重播一個數學 B2／T192 微批（109 個監督位置），HIP 2 重播一個 FineWeb B1／T1024 微批。使用 BF16、混合卷積、分路詞表投影及長序列中段 checkpoint，量前反向，另取一遍獨立核心追蹤。暖機後五次的前／反向中位數分別為數學 **132／240 ms**、FineWeb **273／572 ms**。排名前 32 的核心中，GEMM 在追蹤的 GPU 時間占比分別已達 **50.3%／53.6%**。此區間涵蓋模型前反向，整步 DP4 時間另量。[重播入口](../results/diamondhill-perf/rocm/qwen35-4b-self-distill/sft-single-gcd-profile.py) · [算子追蹤摘要](../results/diamondhill-perf/rocm/qwen35-4b-self-distill/sft-profile/)

各自同卡按預設 hipBLASLt、常規 BLAS、常規 BLAS、預設 hipBLASLt 重播。全域切換到常規 BLAS 後，數學前反向中位數為 **366.1 → 388.4 ms**，FineWeb 為 **845.1 → 876.2 ms**。同種子下數學遮罩一致，FineWeb 有 4 個位置改路；抽樣梯度相對 L2 差分別為 **11.0%／5.0%**。SFT 調優以預設 hipBLASLt 為基準。[同卡反序重播與梯度](../results/diamondhill-perf/rocm/qwen35-4b-self-distill/sft-profile/blas-pair/)

以實際 B2／T192、T256、T320 及 B1／T1024 的前反向擷取 BF16 矩陣形狀、步幅和次數。數學批次的主要熱點是 SwiGLU 投影，FineWeb 還有六次 512 列的詞表前向和各自的輸入、權重梯度。每種微批挑十個最重的形狀搜尋 hipBLASLt 解法，用兩組輸入逐位元比對，保留 25 個表項。512 列詞表前向的獨立測試由 **8.47 降到 5.77 ms**。第一輪掃描載入的舊函式庫缺少重播入口，換成同機已驗證的 `libtune.so` 後重跑四組。[形狀追蹤](../results/diamondhill-perf/rocm/qwen35-4b-self-distill/sft-profile/gemm-shapes/) · [搜尋程式](../results/diamondhill-perf/rocm/qwen35-4b-self-distill/sft-gemm-scan.py) · [逐形狀結果](../results/diamondhill-perf/rocm/qwen35-4b-self-distill/sft-profile/gemm-scan/)

用各自的調優表重播實際微批，數學 T192／T256／T320 分別為 **374.2 → 369.3、416.2 → 409.5、493.2 → 484.6 ms**，FineWeb 為 **855.4 → 831.8 ms**。每組的路由遮罩與所有參數梯度逐位元一致，監督計數和各路 CE 相同。[單 GCD 驗證](../results/diamondhill-perf/rocm/qwen35-4b-self-distill/sft-profile/gemm-replay/summary.json)

正式 SFT 入口以 `--gemm-table` 讀入合併表，在 HIP 0–3 以原版、候選、候選、原版各跑 16 步。每臂計時區間均為 **246,912 輸入位置、145,421 監督 token**，排除四步暖機。兩次相鄰對照分別為 **3,777 → 3,803（+0.71%）** 和 **3,766 → 3,783 位置/s（+0.45%）**。兩組逐步訓練指標和期末抽樣權重雜湊均相同，峰值保留顯存由 **53.60 升至 53.64 GiB/GCD**。旗標載入已驗證的 ROCm 表，訓練期間停用線上搜尋。[完整 DP4 稽核](../results/diamondhill-perf/rocm/qwen35-4b-self-distill/sft-profile/gemm-dp4/summary.json) · [重跑入口](../results/diamondhill-perf/rocm/qwen35-4b-self-distill/sft-pair.sh)

按 Registered-v2 全程 492 步重建數學監督位置分塊。現有表只涵蓋 **807／16,482** 個數學詞表前向塊（**4.9%**），及 **10.6%** 的數學監督位置。數學詞表輸入梯度、權重梯度分別涵蓋 59 及 107 塊。FineWeb 的固定 512 列詞表前向均有對應表項。整步收益取決於重複命中的 SwiGLU 及 FineWeb 形狀，數學詞表的收益需另量常見尾塊。[全程形狀覆蓋](../results/diamondhill-perf/rocm/qwen35-4b-self-distill/sft-profile/gemm-scan/coverage.json)

掃描 512 列與 11 個常見數學尾塊的三種投影，共保留 **24 個**通過兩組輸入逐位元比對的解法。11 個尾塊的詞表權重梯度均選到 hipBLASLt 解法 248，單算子省 **11.8%–18.5%**，其中 161 列由 **4.366 降至 3.560 ms**。[尾塊掃描](../results/diamondhill-perf/rocm/qwen35-4b-self-distill/sft-profile/vocab-tails/) · [候選篩選程式](../results/diamondhill-perf/rocm/qwen35-4b-self-distill/sft-gemm-scan.py)

依照全程 492 步的詞表分塊頻率，在四個實體 MI250 各用一顆 GCD，將解法 248 擴驗到 192 個常見數學尾塊。**163 個**形狀兩組輸入都逐位元一致，且比同卡原解法快至少 2%。這些形狀占 **10,354／16,482 個數學詞表塊（62.8%）**。依出現次數加權，入選的權重梯度 GEMM 時間縮短 **14.3%**。[覆蓋、算子讀數及候選表](../results/diamondhill-perf/rocm/qwen35-4b-self-distill/sft-profile/vocab-dw-index248/summary.json)

用 HIP 0、2、4、6 將 198 項候選表與原有的 25 項表做 DP4 反序配對。每臂跑 16 步，計時窗口均含 **246,912 輸入位置、145,421 監督 token**。兩次相鄰對照分別為 **3,802 → 3,769（−0.86%）** 及 **3,794 → 3,785 位置/s（−0.23%）**，峰值保留顯存均為 53.61 GiB/GCD。逐步訓練指標和期末抽樣權重雜湊一致。正式配方沿用 25 項表。[反序整步結果](../results/diamondhill-perf/rocm/qwen35-4b-self-distill/sft-profile/vocab-tail-dp4/summary.json)

以實際 161／176 個監督位置的數學微批追蹤兩份表。兩組各有三次詞表權重梯度 GEMM，合計由 **13.23 → 10.75 ms** 和 **14.69 → 12.28 ms**。追蹤確認縮短的是實際 SFT 投影時間，整步決策仍以同卡 DP4 反序配對為準。[實際微批追蹤](../results/diamondhill-perf/rocm/qwen35-4b-self-distill/sft-profile/vocab-table-attribution/summary.json)

DeltaNet 的 32 維門控投影另掃前向、輸入梯度與權重梯度。數學 B2／T256 和 FineWeb B1／T1024 共重播 12 個形狀，每個形狀掃 128 個 hipBLASLt 解法。保留 **11 個**快於首尾基準且在兩組輸入逐位元一致的解法。將新表分別接回同一個完整微批，四臂各取九次暖機後讀數中位數。數學 **404.79 → 395.01／402.49 → 400.58 ms（+2.48%／+0.48%）**，FineWeb **−0.09%／−0.06%**。兩種微批的路由、各路 loss、全量參數梯度雜湊一致。FineWeb 沿用原表，數學保留為整步候選。[算子與完整前反向](../results/diamondhill-perf/rocm/qwen35-4b-self-distill/sft-profile/delta-gate-gemm/)

同法補齊數學 B2／T192 及 T320。T192 前反向快 **1.99%／2.05%**，T320 快 **0.39%／0.21%**。兩種負載的路由、各路 loss 和全量參數梯度雜湊一致。T192、T256、T320 合計占 Registered-v2 **87.3%** 的數學 rank 微批。三個長度共選入 **16 個**表項，合併後進入 DP4 整步對照。[兩個長度的完整前反向](../results/diamondhill-perf/rocm/qwen35-4b-self-distill/sft-profile/delta-gate-gemm/math-replay/summary.json)

HIP 4–7 的反序整步配對，每臂計時後 14 步，均處理 **286,080 輸入位置、168,601 監督 token**。加入 16 個數學門控解法後為 **3,943 → 3,958（+0.39%）** 及 **3,950 → 3,949 位置/s（−0.03%）**。兩個對照相差 **0.20%**。峰值保留顯存均為 **54.75 GiB/GCD**，訓練曲線、首尾開發集、期末抽樣權重雜湊和 FLA 分派數一致。新表維持實驗用途。[DP4 原始配對及候選表](../results/diamondhill-perf/rocm/qwen35-4b-self-distill/sft-profile/delta-gate-gemm/dp4/summary.json)

以原 25 項表為對照，另掃四種實際微批追蹤中各 18 個最耗時的主幹 GEMM。移除沿用原算法的候選後，新增 **38 項**、替換 **9 項**。入選解法皆用兩份輸入逐位元核對。63 項表的完整前反向反序重播中，數學 T192、T256、T320 分別快 **0.16%–0.64%、0.81%–0.92%、0.40%–0.49%**，FineWeb 的兩次配對為 **+0.18%／−0.03%**。每臂取九個暖機後讀數的中位數。四種形狀的路由、各路 loss 和全部參數梯度雜湊一致，峰值配置顯存相同。[掃描與合併表](../results/diamondhill-perf/rocm/qwen35-4b-self-distill/sft-profile/backbone-gemms/summary.json) · [單微批反序配對](../results/diamondhill-perf/rocm/qwen35-4b-self-distill/sft-profile/backbone-gemms/replay/summary.json)
另測深路徑 CE 與蒸餾目標共用 `log_softmax`，Top-64 質量大於 0.95 時沿用原本的尾桶計算。數學 B2／T256 前反向為 **408.80 → 408.73 ms**，完整梯度逐位元一致。FineWeb 為 **848.69 → 844.78 ms**，路由遮罩相同，抽樣梯度相對 L2 差 **0.43%**，尾桶 log 機率最大差 **0.0356**。正式配方沿用兩段正規化。首輪重播掛錯函式，命中檢查退出；表中是修正分路呼叫後的結果。[實機與 CPU 尖峰測例](../results/diamondhill-perf/rocm/qwen35-4b-self-distill/sft-profile/deep-normalizer/summary.json)

另在兩個真實數學微批中，只將詞表投影的輸入補到 16 列的倍數，算 CE 前裁回原長。161 → 176 列的前反向由 **362.8 增至 373.5 ms**，153 → 160 列由 **360.6 降至 359.5 ms**。路由遮罩和完整梯度均逐位元一致。對齊的速度收益視形狀而異，已從整步候選中排除這次測試的全域 16 列對齊。[對齊重播](../results/diamondhill-perf/rocm/qwen35-4b-self-distill/sft-profile/vocab-alignment/summary.json)

在 HIP 4／6 合併深、淺兩路的 Tail 前向，交錯路徑沿用自己的 Tail。數學 B2／T256 和 FineWeb B1／T1024 的前反向分別為 **411.5 → 399.2 ms（+3.10%）** 和 **855.5 → 840.4 ms（+1.80%）**。兩組的路由遮罩和交錯 CE 相同，深、淺 CE 有小幅差異，分別有 430／426 個參數張量的梯度位元變動。這個做法留在重播程式中。[Tail 重播](../results/diamondhill-perf/rocm/qwen35-4b-self-distill/sft-profile/paired-tail/summary.json)

以線上路由先決定交錯路徑，再將深、淺、交錯三路的 Tail 輸入合為同一批次。HIP 6 的反序配對各取七個暖機後讀數，數學 B2／T256 完整前反向為 **392.46 → 370.65／391.76 → 370.39 ms（+5.89%／+5.77%）**，FineWeb B1／T1024 為 **737.71 → 714.89／737.27 → 714.68 ms（+3.19%／+3.16%）**。兩種微批的路由遮罩一致，總 loss 差 **+0.000117／−0.000403**，抽樣梯度相對 L2 差 **1.63%／0.89%**，峰值配置各多不到 1 MiB。量測使用保留中間量的 FLA 和同一份 GEMM 表，只涵蓋單個微批及線上路由。另有保留每條路徑原投影形狀的對照，用來定位數值差異。[數學](../results/diamondhill-perf/rocm/qwen35-4b-self-distill/sft-profile/tripled-tail/qwen-tripled-tail-math-256.json) · [FineWeb](../results/diamondhill-perf/rocm/qwen35-4b-self-distill/sft-profile/tripled-tail/qwen-tripled-tail-fineweb-1024.json)

保留各路徑原投影形狀的候選，以同一個 Tail 批次執行其餘算子。數學兩次分別快 **2.26%／1.94%**，FineWeb **1.09%／1.05%**。兩種微批的路由遮罩和記錄的 loss 均逐位元一致，抽樣梯度相對 L2 差分別降至 **0.52%／0.51%**。每種形狀的 17 次候選前向均記到 **527** 次拆分投影分派。這組尚未量測 DP4 整步吞吐及留出集。[數學拆分對照](../results/diamondhill-perf/rocm/qwen35-4b-self-distill/sft-profile/tripled-tail/qwen-tripled-tail-split-math-256.json) · [FineWeb 拆分對照](../results/diamondhill-perf/rocm/qwen35-4b-self-distill/sft-profile/tripled-tail/qwen-tripled-tail-split-fineweb-1024.json)

正式 SFT 的 `--online-tail-mode` 可選 `packed` 或 `split-projections`。兩種選項只在依線上 Router 決定交錯路徑時合併 Tail，oracle 路由及留出評估沿用分路。`split-projections` 在需要重算 Tail 時也沿用分路，以保持重算與原前向的投影相同。HIP 4–7 的六臂配對各跑 **16 步**，取後 **14** 步，比較同卡的分路、兩種合併配置與其反序。正式入口同步保留每個 rank 的 Tail 分派數、首步梯度及 AdamW 稽核、完整訓練曲線和首尾留出集。[SFT 選項](../qwen_native_skip_sft.py) · [配對入口](../results/diamondhill-perf/rocm/parity-packed-gqa-forward/screen.sh) · [結果核對](../results/diamondhill-perf/rocm/qwen35-4b-self-distill/sft-stress-audit.py)

在 HIP 0 從正式入口重播同一個線上路由數學微批，合併三路投影的兩次配對為 **392.62 → 369.75／391.96 → 369.91 ms（+6.19%／+5.96%）**。路由遮罩一致，loss 差 **+0.000117**，抽樣梯度相對 L2 差 **1.63%**，與早先獨立探針吻合。[正式入口重播](../results/diamondhill-perf/rocm/qwen35-4b-self-distill/sft-profile/tripled-tail/qwen-tripled-tail-entry-math-256.json)

同一 HIP 0 的 FineWeb `split-projections` 兩次配對快 **0.94%／1.12%**。路由遮罩與 loss 逐位元一致，抽樣梯度相對 L2 差為 **0.51%**，重現 HIP 6 的數值結果。[HIP 0 FineWeb](../results/diamondhill-perf/rocm/qwen35-4b-self-distill/sft-profile/tripled-tail/qwen-tripled-tail-split-entry-fineweb-1024.json)

HIP 4–7 的六臂配對完成。完全合併的兩次配對由 **3,996 → 4,072** 和 **4,004 → 4,111 輸入位置/s（+1.91%／+2.67%）**。保留原投影形狀則快 **0.67%／0.62%**。各臂比較相同的 **286,080 輸入位置、168,601 監督 token**。完全合併的峰值保留顯存從 **54.75 增至 54.84 GiB/GCD**，數學交錯 CE **−0.003554**、FineWeb CE **+0.001616**、路由 Spearman **−0.00997**。兩種合併的首步梯度、AdamW 及終點權重雜湊都和分路有差。另接一對 64 步完全合併與分路比對末段品質。[六臂完整稽核](../results/diamondhill-perf/rocm/qwen35-4b-self-distill/sft-profile/tripled-tail/dp4/summary.json)

64 步配對取後 62 步，兩臂各處理 **1,254,400 輸入位置、726,451 監督 token**。分路 **4,160.61**，完全合併 **4,199.56 輸入位置/s（+0.94%）**。兩者峰值保留顯存均約 **56.68 GiB/GCD**。完全合併的數學交錯 CE **+0.005037**、FineWeb CE **+0.000061**、路由 Spearman **+0.00343**，維持為選配。[64 步配對稽核](../results/diamondhill-perf/rocm/qwen35-4b-self-distill/sft-profile/tripled-tail/dp4-long/summary.json)

重建 Registered-v2 的 492 步排程後，右側填充佔數學微批 **13.16%** 的輸入位置。只在 FFN 略過填充，注意力、DeltaNet 與路由仍讀原張量。B2／T192 的兩次前反向配對慢 **0.32%／1.79%**，T256 則分別快 **0.33%**、慢 **1.34%**。抽樣梯度相對 L2 分別為 **11.32%／18.45%**，T256 有四個位置改走另一條路徑。SFT 繼續使用完整形狀的 FFN。[T192](../results/diamondhill-perf/rocm/qwen35-4b-self-distill/sft-profile/compact-ffn/qwen-compact-ffn-math-192.json) · [T256](../results/diamondhill-perf/rocm/qwen35-4b-self-distill/sft-profile/compact-ffn/qwen-compact-ffn-math-256.json)

### 單 GCD 與 RTX 4090 同批前反向

DiamondHill HIP 6 與本機兩張獨占的 4090 使用相同 Registered-v2 輸入、標籤、提示遮罩及固定交錯路由。三個資料檔、模型配置、權重索引及兩個權重分片的 SHA-256 一致。兩套執行環境分別為 PyTorch 2.12.0a0 ROCm 及 2.11.0 CUDA 13.0，均採 BF16、相同的 FLA DeltaNet、原版卷積前向及 FLA 反向。四次暖機後取九次重播的中位數，計時範圍是單個微批的模型前反向。

| 微批 | MI250 前反向 | RTX 4090 前反向 | MI250 相對吞吐 |
| --- | ---: | ---: | ---: |
| 數學 B2／T256 | 417.1 ms | 280.7 ms | **67.3%** |
| FineWeb B1／T1024 | 846.1 ms | 525.7 ms | **62.1%** |

兩端的固定路由遮罩逐位元一致。數學的反向為 **275.3／164.8 ms**，FineWeb 為 **572.4／345.8 ms**（MI250／4090），約占前反向延遲差距的八成和七成。另量保留線上路由的前反向，兩種微批的相對吞吐為 **69.6%／61.8%**。該次數學微批兩列的深路徑位置數在兩平台各差一個，固定路由結果採用相同遮罩比較。[兩平台原始時間與遮罩雜湊](../results/diamondhill-perf/rocm/qwen35-4b-self-distill/sft-profile/matched-backends/summary.json)

用相同的 FineWeb 微批另取一趟只涵蓋反向的核心追蹤。按符號名稱加總，BF16 GEMM 在 MI250／4090 佔 **323.60／205.87 ms**，可識別的 FLA DeltaNet chunk 與 WY 核心佔 **50.05／12.27 ms**，因果卷積反向佔 **3.91／1.26 ms**。FLA 的反向狀態遞推為 **12.31／2.05 ms**，反向重算的正向狀態遞推為 **10.14／1.40 ms**。符號用途不明的融合核心歸入其餘項目。這些數值是單趟核心時間加總，未啟用 profiler 的反向重播中位數另列。第一次追蹤依 PyTorch 父區段歸因，漏掉 autograd 工作者分派的核心，已用直接框住反向的追蹤重測。[反向追蹤與分類規則](../results/diamondhill-perf/rocm/qwen35-4b-self-distill/sft-profile/matched-backends/trace/summary.json)

### DP4 訓練期間使用空閒 GCD

SFT 若使用 HIP 0–3，其餘 HIP 4–7 位於另外兩張實體 MI250。單 GCD 交錯計時可並行使用 HIP 4、6，並確認同封裝的 HIP 5、7 無 GPU 程序。SFT 若使用 HIP 4–7，則可對調，由 HIP 0、2 各跑一個對照。若 SFT 橫跨四張實體卡，剩下的 GCD 都有同封裝鄰居在訓練，優先用來做短程正確性重播及編譯。每次開跑前用 PCI BDF 對齊 HIP 與 AMD SMI 的裝置編號。DP4 擴展效率及吞吐的正式比較需避免同時進行的多卡傳輸。

在 HIP 4、6 分別掃描 FLA 的正向及反向狀態遞推。每種形狀掃描 12 組 value 分塊、wave 數與 pipeline 深度，輸出和五項輸入梯度均與預設配置逐位元一致。單層完整 GDN 前反向的最佳速度比分別為數學 B2／T256 **1.065×、1.074×**，FineWeb B1／T1024 **1.043×、1.286×**。每次只修改正向或反向其中一個核心，輸入為合成張量。入選配置皆無暫存器溢出，FineWeb 的最佳反向配置使用 **64 KiB LDS**。[掃描程式](../results/diamondhill-perf/rocm/qwen35-4b-self-distill/operators.py) · [算子掃描結果](../results/diamondhill-perf/rocm/qwen35-4b-self-distill/sft-profile/fla-recurrence/summary.json)

把各形狀入選的兩個核心合用，重播 Registered-v2 的完整 4B 前反向。數學 B2／T192 的兩次相鄰比較快 **0.36%／0.47%**。指定 B2／T256 後，兩次比較為 **409.26 → 407.87 ms（+0.34%）** 和 **414.06 → 407.18 ms（+1.69%）**。FineWeb B1／T1024 為 **+0.05%／+0.01%**。三種微批的路由遮罩、各路 CE 及所有參數梯度均相同。每臂只記一個暖機後微批，幅度有波動。FineWeb 的單層提速沒有轉成可辨識的完整前反向收益。[重播稽核](../results/diamondhill-perf/rocm/qwen35-4b-self-distill/sft-profile/fla-recurrence/replay/summary.json)

在 HIP 4 和 6 分別掃描 Q/K 等梯度的合併核心及 WY 反向。保留前向中間量、16 個 Q/K 頭和 32 個 V 頭，對數學 B2／T256、含長度 1 和 3 的變長輸入，以及有初始狀態的 B1／T1024 各掃 **18 組**。合併梯度核心的 **BV=32、兩 wave、單級流水**通過三種輸入的完整輸出、終態和梯度位元核對。三種輸入的前反向反序配對分別快 **4.40%／0.88%**、**2.68%／0.54%**、**0.82%／1.45%**。WY 只有變長輸入在兩次鄰接對照都量到穩定方向。這是單層合成張量；正式 SFT 中 Q/K 先複製至 32 頭，並使用 key-first 狀態，該布局另做掃描。[合併梯度](../results/diamondhill-perf/rocm/qwen35-4b-self-distill/sft-profile/fla-pullback/query-key.json) · [WY 反向](../results/diamondhill-perf/rocm/qwen35-4b-self-distill/sft-profile/fla-pullback/wy.json)

完成正式 SFT 的重複 Q/K 布局掃描後，把 **BV=32、兩 wave、單級流水**接回三種 Registered-v2 真實微批。兩臂相同的 GEMM 表、保留 FLA 前向中間量，並停用中段重算。每臂取九個暖機後讀數的中位數。B2／T192 的完整前反向快 **0.14%／0.49%**，B2／T256 快 **0.10%／0.15%**，B1／T1024 快 **0.12%／0.01%**。三種形狀均有 **630 次**候選分派，路由、各路 loss 和所有參數梯度逐位元一致，配置顯存相同。WY 另留 **BV=64、兩 wave、兩級流水**給數學 T192 重播。[SFT 布局合成掃描](../results/diamondhill-perf/rocm/qwen35-4b-self-distill/sft-profile/fla-pullback/sft/) · [真實微批反序配對](../results/diamondhill-perf/rocm/qwen35-4b-self-distill/sft-profile/fla-pullback/sft-replay/)

在真實數學 B2／T192 上，WY 的 **BV=64** 配置兩次分別慢 **0.11%／0.38%**。路由與各路 loss 相同，有 **401 個參數張量**的梯度位元不同，抽樣梯度相對 L2 差 **1.08%**。增大 BV 會改變 WY 反向中對 V 維的分塊求和，合成張量上的位元一致性未延伸至真實 SFT。WY 保留原配置。[T192 反序配對與梯度差異](../results/diamondhill-perf/rocm/qwen35-4b-self-distill/sft-profile/fla-pullback/sft-replay/wy-replay-192.json)

以原本前向複製 Q/K 至 32 頭為對照，使用 16 個 Q/K 頭跑 FLA 前向並保留每頭梯度至 L2 正規化反向結束。三種合成輸入的前向與 `dQ` 逐位元一致，其餘梯度在 `chunk_bwd_dv_local` 後開始分歧。只在這個核心恢復 32 個 Q/K 頭，三種形狀的原始測例及零值／反號上游梯度壓測都恢復逐位元一致。整個反向恢復 32 頭也通過，並可把前向所需的 Q/K 儲存量減半。後者在 B2／T192、B2／T256、B1／T1024 的兩次交錯速度比分別是 **1.017×／1.063×、0.991×／1.127×、1.015×／1.018×**。這些是單個 DeltaNet 算子的數字。[逐核心比對](../results/diamondhill-perf/rocm/qwen35-4b-self-distill/sft-profile/fla-gva-grad/stages-hip2.json) · [僅在反向複製的對照](../results/diamondhill-perf/rocm/qwen35-4b-self-distill/sft-profile/fla-gva-grad/replication-hip2.json)

在 HIP 0 和 2 用 Registered-v2 真實微批重播前向用 16 個 Q/K 頭、反向展開至 32 頭的版本。每臂取七個暖機後的前反向中位數。數學 B2／T256 前反向為 **400.80 → 397.67／395.72 → 396.14 ms**，FineWeb B1／T1024 為 **738.26 → 738.44／734.51 → 739.90 ms**，未量到穩定提速。峰值配置顯存分別少 **140／272 MiB**，路由遮罩、各路 loss 及全部參數梯度逐位元一致。[數學](../results/diamondhill-perf/rocm/qwen35-4b-self-distill/sft-profile/fla-gva-grad/qwen-grouped-delta-replay-256.json) · [FineWeb](../results/diamondhill-perf/rocm/qwen35-4b-self-distill/sft-profile/fla-gva-grad/qwen-grouped-delta-replay-1024.json)

把 16 頭及 32 頭的 `chunk_bwd_dv_local` 對齊至 32 頭自選的四個 wave、三級流水後，三種合成形狀的所有輸入梯度逐位元一致。這個對照保留原本的 16 頭讀取，將差異收窄至調優選型。[固定同一核心配置的梯度核對](../results/diamondhill-perf/rocm/qwen35-4b-self-distill/sft-profile/fla-gva-grad/matched-local-config-hip2.json)

以同一配置重播整個 Registered-v2 數學及 FineWeb 微批，兩組的路由、各路 loss 和完整梯度皆逐位元一致，峰值配置顯存同樣少 **140／272 MiB**。兩次交錯都比對照慢 **0.06%–0.76%**，維持為顯存候選。[數學](../results/diamondhill-perf/rocm/qwen35-4b-self-distill/sft-profile/fla-gva-grad/qwen-grouped-delta-matched-local-256.json) · [FineWeb](../results/diamondhill-perf/rocm/qwen35-4b-self-distill/sft-profile/fla-gva-grad/qwen-grouped-delta-matched-local-1024.json)

另把 `chunk_bwd_dv_local` 的 QK 乘積共用給兩個 value head，各自保留 gate、因果遮罩與 BF16 捨入。固定 **BV=64、四個 wave、兩頭展開**的核心，在 T192、T256、T1024 與含長度 1／3 的變長樣本四組輸入皆與 32 Q/K 頭參考逐位元一致。編譯產物使用 **16 KiB LDS**，未回報 spill。和 16 頭的 FLA 包裝函式交錯量測，T192 **100.2 → 29.4／100.7 → 28.4 µs**，T256 **101.0 → 37.7／100.8 → 37.7 µs**，T1024 **109.2 → 55.6／108.7 → 55.0 µs**。這些時間包含裝置端提交，整模型收益另以真實微批評估。[數學形狀](../results/diamondhill-perf/rocm/qwen35-4b-self-distill/sft-profile/fla-gva-grad/qwen-fla-paired-local-math.json) · [長序列及變長形狀](../results/diamondhill-perf/rocm/qwen35-4b-self-distill/sft-profile/fla-gva-grad/qwen-fla-paired-local-long.json)

兩組真實 Registered-v2 微批重播皆通過路由、各路 loss 與完整梯度的逐位元檢查。每臂取七個暖機後讀數，數學的前反向分別慢 **0.44%／0.56%**，FineWeb 慢 **0.02%／0.02%**。另追蹤各一趟反向確認實際分派。數學的 `dV` 核心時間加總 **1.483 → 1.648 ms**，FineWeb **2.382 → 2.100 ms**。此差不到真實微批反向的 **0.1%**。候選留在重播入口。[數學配對](../results/diamondhill-perf/rocm/qwen35-4b-self-distill/sft-profile/fla-gva-grad/qwen-grouped-delta-paired-local-256.json) · [FineWeb 配對](../results/diamondhill-perf/rocm/qwen35-4b-self-distill/sft-profile/fla-gva-grad/qwen-grouped-delta-paired-local-1024.json) · [核心追蹤](../results/diamondhill-perf/rocm/qwen35-4b-self-distill/sft-profile/fla-gva-grad/)

### 共用 Gate／Up 的權重梯度 GEMM

兩項 SwiGLU 投影共用同一份輸入，將上游梯度沿特徵維拼接，再用單次矩陣乘法算出兩項權重梯度，輸入梯度維持兩次矩陣乘法。在 HIP 0 用原模型重播數學 B2／T256 與 FineWeb B1／T1024。只合併權重梯度時，數學慢 **0.18%–0.55%**、FineWeb 快 **0.08%–0.43%**，路由遮罩和全部參數梯度均逐位元一致。再合併前向投影時，數學慢 **1.33%–2.78%**，FineWeb 約持平或慢 0.60%，兩組各有 **426** 個參數張量的梯度位元變動。前向權重用共用儲存區，對照也使用同一份權重。第一次 CPU 檢查抓到拼接軸錯誤，修正後連續與跨步輸入的 FP32／BF16 梯度檢查均通過。這組只量單微批前反向。[重播與逐步數值](../results/diamondhill-perf/rocm/qwen35-4b-self-distill/sft-profile/paired-gate-up/summary.json)

另將 FFN 權重梯度和輸入梯度排到不同串流。副串流最多排四個矩陣乘法，首次直接寫入 BF16 梯度，後續依同一順序累加。計時包含等待副串流。兩種實際 Registered-v2 微批在所有配置下的路由、各路 loss、全量梯度與峰值配置顯存均相同。只移 Gate／Up 時，數學快 **1.25%**、慢 **0.44%**，FineWeb 快 **0.54%／0.39%**。連同 Down 移出時，數學快 **0.19%／0.03%**，FineWeb 快 **1.35%／1.23%**。這組只在單 GCD 重播，候選的手動梯度寫回尚未接入 DP4 的同步。[四組反序配對](../results/diamondhill-perf/rocm/qwen35-4b-self-distill/sft-profile/deferred-projections/) · [重播入口](../results/diamondhill-perf/rocm/qwen35-4b-self-distill/sft-single-gcd-profile.py)

只移詞表權重梯度時，先在副串流累積三路投影，再與原嵌入梯度合流。數學 B2／T256 的兩次前反向配對快 **1.26%／1.18%**，FineWeb B1／T1024 快 **1.71%／1.04%**，峰值配置少 **459／735 MiB**。兩組路由、各路 loss 與完整梯度逐位元一致。[數學](../results/diamondhill-perf/rocm/qwen35-4b-self-distill/sft-profile/deferred-projections/qwen-deferred-sft-projections-vocab-256.json) · [FineWeb](../results/diamondhill-perf/rocm/qwen35-4b-self-distill/sft-profile/deferred-projections/qwen-deferred-sft-projections-vocab-1024.json)

同時把詞表和全部 FFN 的權重梯度排入同一副串流後，兩個微批都只在最後一層 Tail 的 Down 權重梯度看到差異。抽樣梯度相對 L2 為 **5.82%／3.73%**，兩微批累積梯度雜湊也有差。最後一層 Down 維持原反向，或為每個 Down 複製獨立的上游梯度，都恢復了單微批及兩微批累積梯度的逐位元一致。複製方案在兩次數學配對快 **1.20%／1.06%**，FineWeb 快 **2.99%／3.10%**，配置峰值少 **459／735 MiB**。結果支持副串流讀取的上游梯度需要儲存隔離。[合併、分路與複製對照](../results/diamondhill-perf/rocm/qwen35-4b-self-distill/sft-profile/deferred-projections/)

DP4 同步稽核在 **HIP 4–7** 比較四步原版與候選。每 rank 每步先用副串流執行八個數學 `no_sync` 微批，接著以原反向處理一個 FineWeb 微批並觸發 DDP 歸約。候選每 rank 實際延後 **5,088–5,094** 次權重梯度。第 **1、4** 步的歸約與裁切後完整梯度、更新後參數和各 rank 的 ZeRO-1 AdamW 分片都與原版逐位元一致。四步訓練指標及首尾留出評估亦一致。此配對驗證的是數學梯度累積後的同步，FineWeb 同步微批維持原路徑。端點雜湊有額外同步與傳輸開銷，因此這輪只報正確性。重跑使用 `qwen-deferred-math-dp4` 計畫及 `deferred-math-dp4` 稽核協定。[四卡同步稽核](../results/diamondhill-perf/rocm/qwen35-4b-self-distill/sft-profile/deferred-projections/dp4-sync/summary.json)

### DeltaNet 輸出的閘控 RMSNorm

在 HIP 4，用 Inductor 編譯全部 24 個 DeltaNet 的輸出正規化與 SiLU 閘控，開啟 BF16 捨入模擬。數學 B2／T256 的配對速度比分別為 **+3.36%／+4.17%**，FineWeb B1／T1024 為 **+2.97%／+4.14%**。兩種微批的線上路由各有兩個位置變動，首步抽樣梯度相對 L2 差分別為 **14.03%／3.68%**。另做固定原路由的重播，並另外測試保留原 RMS 統計及 SiLU，只融合後續逐元素乘法。[完全融合的成對重播](../results/diamondhill-perf/rocm/qwen35-4b-self-distill/sft-profile/compiled-gdn-norm/summary.json)

固定原路由後，完全融合的數學及 FineWeb 抽樣梯度相對 L2 仍為 **6.76%／2.88%**。沿用原 RMS 統計與 SiLU 時，兩個微批的路由和全部記錄的 loss 逐位元一致，抽樣梯度相對 L2 降至 **1.04%／0.68%**。這一版把隱狀態的 FP32 轉型拆成兩個分支，會讓回傳的兩項梯度分開捨入。共享同一次轉型的候選已另外重播。[固定路由及局部融合稽核](../results/diamondhill-perf/rocm/qwen35-4b-self-distill/sft-profile/compiled-gdn-norm/audit/summary.json)

共享 FP32 轉型後，數學／FineWeb 的梯度差降至 **0.96%／0.56%**。再用 PyTorch 依原來的順序執行乘法、轉型與梯度歸約後，兩個微批的線上路由、loss 和所有參數梯度均逐位元一致。CPU 的 FP32／BF16 小測亦逐位元相同。單 GCD 反序重播中，數學 **+0.14%／−0.13%**，FineWeb **+1.47%／+0.67%**。每臂只取一個暖機後微批。[共享轉型](../results/diamondhill-perf/rocm/qwen35-4b-self-distill/sft-profile/compiled-gdn-norm/shared-cast/summary.json) · [沿用原算術的反向](../results/diamondhill-perf/rocm/qwen35-4b-self-distill/sft-profile/compiled-gdn-norm/native-backward/summary.json)

再把反向逐元素運算交給 Inductor，兩項梯度歸約仍用 PyTorch。兩個微批的路由和 loss 相同，數學／FineWeb 的抽樣梯度相對 L2 為 **1.06%／0.54%**。數學慢 **0.53%–1.23%**，FineWeb 快 **1.08%–1.73%**。逐位元一致的實測配置是融合部分前向、沿用原反向算術。[反向逐元素融合稽核](../results/diamondhill-perf/rocm/qwen35-4b-self-distill/sft-profile/compiled-gdn-norm/compiled-backward-pointwise/summary.json)

### 保留 DeltaNet 的前向中間量

沿用 0.8B 的 FLA 探針，在獨立載入的模組保留前向 WY 和遞推中間值，供反向直接讀取。同卡數學 B2／T256 的完整前反向快 **1.50%／3.00%**；峰值配置 **17.28 → 17.84 GiB**。FineWeb B1／T1024 的反序配對快 **1.31%**，峰值 **20.24 → 20.90 GiB**。FineWeb 的正序對照單次耗時 1,074 ms，明顯高於反序對照的 845 ms，原值保留供稽核。兩種微批的路由、loss 和所有參數梯度皆逐位元一致。[單 GCD 反序重播](../results/diamondhill-perf/rocm/qwen35-4b-self-distill/sft-profile/fla-retention/summary.json)

HIP 4–7 的 DP4 反序對照每臂 16 步，取後 12 步。每臂都有 **246,912 輸入位置、145,421 監督 token**，使用同一份 25 項 GEMM 表。兩組吞吐分別為 **3,790 → 3,836（+1.22%）** 和 **3,789 → 3,838 位置/s（+1.30%）**。峰值保留顯存 **53.54 → 54.75 GiB/GCD**。候選兩臂每 rank 分派 **5,904** 次，四臂的逐步訓練指標、初末開發集及終點抽樣權重雜湊一致。完整梯度的逐位元核對來自前述單微批重播。[DP4 時間與稽核](../results/diamondhill-perf/rocm/qwen35-4b-self-distill/sft-profile/fla-retention/dp4/summary.json) · [重跑方案](../results/diamondhill-perf/rocm/qwen35-4b-self-distill/sft-pair.sh)

部分保留模式只保存遞推狀態與更新後的 V，反向單獨重算 W。4B 的 16K／32V 頭稽核涵蓋數學 B2／T256、含長度 1 和 3 的變長批次，以及帶初始狀態的 FineWeb B1／T1024。兩種保留模式的輸出、終態與所有輸入梯度均與原 FLA 逐位元一致。[4B GVA 算子稽核](../results/diamondhill-perf/rocm/qwen35-4b-self-distill/sft-profile/fla-retention/state-variants/gva.json)

在 HIP 6 以 Registered-v2 實際微批做同卡反序重播，每臂取五個暖機後讀數。部分保留比完整保留少用 **0.14 GiB（數學）／0.16 GiB（FineWeb）** 配置顯存，完整前反向耗時多 **0.27%–0.45%／0.16%–0.26%**。兩個微批的路由遮罩、loss 和全部參數梯度逐位元一致。完整保留仍是吞吐優先的方案。[數學](../results/diamondhill-perf/rocm/qwen35-4b-self-distill/sft-profile/fla-retention/state-variants/math.json) · [FineWeb](../results/diamondhill-perf/rocm/qwen35-4b-self-distill/sft-profile/fla-retention/state-variants/fineweb.json) · [重跑入口](../results/diamondhill-perf/rocm/qwen35-4b-self-distill/retained-state-replay.sh)

### 4B 長序列中段的激活重算

在 HIP 4 重播相同的 Registered-v2 FineWeb B1／T1024 微批。兩臂都保留 FLA 中間值、使用同一份 25 項 GEMM 表，並保留詞表頭的反向張量。每臂取五個暖機後前反向讀數的中位數。

| 中段 checkpoint 策略 | 基線／候選前反向 | 基線／候選峰值配置 |
| --- | --- | --- |
| 只重算完整路徑 | **815.16 → 782.89／813.57 → 782.83 ms** | **20.96 → 22.15 GiB** |
| 兩路都保留激活 | **816.26 → 742.36／813.18 → 741.77 ms** | **20.96 → 25.23 GiB** |

兩組的路由遮罩、三路 CE、總 loss 和所有參數梯度均逐位元一致。每種策略各重播 13 個微批，12 層中段的呼叫數由 **624** 降至 **468** 或 **312**，與少重算一條或兩條路徑吻合。第一次載入 FLA 核心的冷啟動另有紀錄，未納入表中。SFT 可用 `--long-middle-checkpoint deep-only` 或 `--long-middle-checkpoint none` 選擇策略。[單 GCD 配對](../results/diamondhill-perf/rocm/qwen35-4b-self-distill/sft-profile/middle-checkpoints/fineweb-hip4.json) · [SFT 入口](../qwen_native_skip_sft.py)

HIP 4–7 的 DP4 反序配對使用正式 SFT 入口和 BF16 ZeRO。每臂八步取後六步，均處理 **120,832** 個輸入位置和 **71,210** 個監督 token。停用中段重算後的整步吞吐為 **3,733 → 3,770（+1.00%）** 和 **3,754 → 3,791 位置/s（+0.97%）**，兩個基線相差 **0.58%**。四臂最高保留顯存都是 **54.75 GiB/GCD**。逐步訓練指標、初末開發集和期末抽樣權重雜湊一致，FLA 分派由 **11,808 降至 11,232**。顯存結論涵蓋這八步混合批次，兩個新策略均以選項啟用。[DP4 整步配對](../results/diamondhill-perf/rocm/qwen35-4b-self-distill/sft-profile/middle-checkpoints/dp4/summary.json)

再從種子 3417 的 492 個 Registered-v2 更新選出 18 步，涵蓋全部七個 640-token 數學微批、每 rank 監督位置最密與更新內總對齊位置最多的批次，以及兩個 epoch 的最後一步。各臂從相同權重出發，重播選出的數學與 FineWeb 資料，前兩步暖機。16 個計時步均處理 **363,648** 個輸入位置和 **218,647** 個監督 token。停用中段重算的兩次配對為 **3,918 → 4,030（+2.88%）** 和 **3,987 → 4,018 位置/s（+0.80%）**，基線波動為 **1.76%**。最高保留顯存為 **56.84 → 56.82 GiB/GCD**，曲線、初末開發集及期末抽樣權重雜湊一致。Registered-v2 的兩種形狀測試都支持使用 `--long-middle-checkpoint none`。[壓力測試及完整選批紀錄](../results/diamondhill-perf/rocm/qwen35-4b-self-distill/sft-profile/middle-checkpoints/stress-dp4/summary.json)

### 預先建立 SFT 的監督位置索引

數學批次在 CPU 配批時產生監督位置和解碼位置。FineWeb 批次按固定提示長度直接在裝置上建立索引。兩路沿用原本的展平順序。HIP 2 的實際數學 B2／T256 和 FineWeb B1／T1024 重播均少呼叫兩次 `nonzero` 和三次 `masked_select`，兩種微批的路由、loss 與所有參數梯度逐位元一致。

每臂取五個暖機後讀數。數學前反向由 **395.18 → 390.51／392.70 → 390.86 ms**，FineWeb 由 **740.67 → 735.88／740.08 → 736.28 ms**，峰值配置分別維持 **17.90／25.23 GiB**。單 GCD 重播在計時前備好索引。SFT 入口的 `--precompute-token-indices` 另以 DP4 整步測量配批成本。[數學](../results/diamondhill-perf/rocm/qwen35-4b-self-distill/sft-profile/prebuilt-indices/math-hip2.json) · [FineWeb](../results/diamondhill-perf/rocm/qwen35-4b-self-distill/sft-profile/prebuilt-indices/fineweb-hip2.json)

HIP 4–7 使用停用中段重算的配方，再只切換預建索引。八步反序配對各取後六步，四臂均處理 **120,832** 個輸入位置與 **71,210** 個監督 token。計入配批後為 **3,771 → 3,904（+3.52%）** 和 **3,785 → 3,895 位置/s（+2.90%）**，峰值保留顯存均為 **54.75 GiB/GCD**。訓練曲線、初末開發集、期末抽樣權重雜湊及 FLA 分派數均一致。這組使用原本從裝置讀取的交錯路徑長度，預建索引的收益獨立量測。[DP4 反序配對](../results/diamondhill-perf/rocm/qwen35-4b-self-distill/sft-profile/prebuilt-indices/dp4/summary.json)

單列 FineWeb 的 128 個提示位置和 896 個候選解碼位置，由 30% 深路徑比例決定保留 **397** 個位置。將這個長度直接交給 gather/scatter 後，HIP 2 的反序配對前反向為 **737.80 → 735.13／738.51 → 735.08 ms**。兩臂皆使用預建索引，候選少一次裝置讀取純量，路由遮罩和全部參數梯度逐位元一致。整個配方另做包含配批與偏長批次的 DP4 壓力測試。[固定長度重播](../results/diamondhill-perf/rocm/qwen35-4b-self-distill/sft-profile/prebuilt-indices/active-width-fineweb-hip2.json)

HIP 4–7 把預建索引、固定單列長度與停用長序列中段重算合併，對照保留長序列中段重算的原配方。沿用 18 步 Registered-v2 壓力批次，每臂計時後 16 步，含 **363,648 輸入位置、218,647 監督 token**。兩次反序配對為 **3,977 → 4,135（+3.98%）** 和 **3,971 → 4,135 位置/s（+4.13%）**。兩個對照相差 **0.16%**，峰值保留顯存 **56.84 → 56.82 GiB/GCD**。四臂曲線、首尾開發集及期末抽樣權重雜湊一致。這組確立了合併配方在該壓力批次上的收益。[四臂結果及批次清單](../results/diamondhill-perf/rocm/qwen35-4b-self-distill/sft-profile/prebuilt-indices/combined-stress-dp4/summary.json)

數學微批的不同列可能分到不同數量的深路徑 token。線上路由只讀 Writer 特徵，因此可在深、淺 Reader 前提交路由遮罩及寬度的非同步複製，交錯路徑只等這份純量就緒。兩臂皆已預建監督位置，並停用長序列中段重算。T192 前反向快 **0.15%／0.14%**，T256 快 **1.68%／1.50%**，各取七個暖機後讀數的中位數。路由、各路 loss、全部參數梯度逐位元一致，峰值配置顯存相同。正式入口提供 `--prefetch-route-width`，適用於有預建 token 索引的線上路由。[T192](../results/diamondhill-perf/rocm/qwen35-4b-self-distill/sft-profile/prebuilt-indices/route-width-prefetch/qwen-route-width-192.json) · [T256](../results/diamondhill-perf/rocm/qwen35-4b-self-distill/sft-profile/prebuilt-indices/route-width-prefetch/qwen-route-width-256.json)

同口徑補測 T320 與 T448，各快 **0.34%／0.47%** 和 **0.32%／0.19%**。兩種形狀的路由、loss、全部參數梯度均逐位元一致。[T320](../results/diamondhill-perf/rocm/qwen35-4b-self-distill/sft-profile/prebuilt-indices/route-width-prefetch/qwen-route-width-320.json) · [T448](../results/diamondhill-perf/rocm/qwen35-4b-self-distill/sft-profile/prebuilt-indices/route-width-prefetch/qwen-route-width-448.json)

線上路由確定後，可把交錯 Reader 放到副串流，和主串流的深、淺 Reader 重疊。兩組皆預取路由寬度。T192 的完整前反向為 **−0.76%／+0.37%**，T256 為 **−1.19%／−1.11%**，路由、loss、全量參數梯度逐位元一致。[T192](../results/diamondhill-perf/rocm/qwen35-4b-self-distill/sft-profile/prebuilt-indices/concurrent-readers/qwen-concurrent-readers-192.json) · [T256](../results/diamondhill-perf/rocm/qwen35-4b-self-distill/sft-profile/prebuilt-indices/concurrent-readers/qwen-concurrent-readers-256.json)

`--cache-math-batches` 在啟動時執行原配批，把每個 rank 自己的數學微批常駐於該 GCD。以完整 Registered-v2 的 492 步稽核，各 rank 的張量為 **44.4–48.7 MiB**。在 HIP 0 另把最大負載的 rank 全部 **3,936** 個微批實際載入，再逐元素核對 CPU 配批、遮罩及索引。配置顯存增加 **50.1 MiB**，該次配批與傳輸共 **0.72 秒**，測試只載入資料。[完整資料序列稽核](../results/diamondhill-perf/rocm/qwen35-4b-self-distill/sft-profile/prebuilt-indices/route-width-prefetch/full-math-cache.json)

HIP 4–7 依序跑三臂及反序，各臂取後 14 步，固定 **286,080 輸入位置、168,601 監督 token**。提前讀寬度單獨快 **0.43%／0.02%**，再加數學批次快取快 **1.22%／1.36%**。組合從 **3,953 → 4,018** 和 **3,968 → 4,023 位置/s**，計入本段快取建置成本仍快 **1.62%／1.34%**。各 rank 預取 **67–72 次**路由寬度，六臂的訓練曲線、首尾開發集和期末抽樣權重雜湊一致；峰值保留顯存約 **54.75 GiB/GCD**。[六臂原始配對](../results/diamondhill-perf/rocm/qwen35-4b-self-distill/sft-profile/prebuilt-indices/route-width-prefetch/dp4/summary.json)

同一配方在 HIP 4–7 以偏長批次跑四臂，各取 18 步中的後 16 步。固定 **363,648 輸入位置、218,647 監督 token**，吞吐為 **4,128 → 4,162** 和 **4,121 → 4,166 位置/s**，計入快取建置快 **0.79%／1.05%**。兩個候選的峰值保留顯存由 **56.818 升至 56.822 GiB/GCD**。逐步訓練、首尾開發集、FLA 分派、末步抽樣權重雜湊及資料清單均一致。部分跑次與另一組實體卡上的探針共用主機。[長批次配對與資料核對](../results/diamondhill-perf/rocm/qwen35-4b-self-distill/sft-profile/prebuilt-indices/route-width-prefetch/stress-dp4/summary.json)

### SwiGLU 中間值與顯存

用原生 SiLU 產生 128 KiB 的 BF16 查表。前向在同一核心查表並乘上 Up，反向合併兩項乘法並沿用原生 SiLU 反向，省去保存整份 SiLU 中間值。在 **65,280 種有限 BF16 Gate 編碼**上，輸出、Gate 梯度和 Up 梯度均逐位元一致。實際數學 B2／T256、FineWeb B1／T1024 微批的路由、loss 和全量參數梯度一致，峰值配置分別降 **0.41／0.78 GiB**。完整前反向的兩次配對分別為數學 **+0.09%／−1.04%**、FineWeb **+0.35%／+0.30%**。這組是單微批重播，整步保留顯存另待驗證。[數學](../results/diamondhill-perf/rocm/qwen35-4b-self-distill/sft-profile/swiglu-lookup/qwen-lookup-swiglu-256.json) · [FineWeb](../results/diamondhill-perf/rocm/qwen35-4b-self-distill/sft-profile/swiglu-lookup/qwen-lookup-swiglu-1024.json)

另把剩餘的 SiLU 反向合併進同一核心，保留原來的乘法順序和傳給 SiLU 前的 BF16 捨入。有限 BF16 Gate 編碼及兩個實際微批的稽核均逐位元一致，配置顯存同樣省 **0.41／0.78 GiB**。完整前反向的兩次配對為數學 **−0.02%／+0.80%**、FineWeb **+0.22%／+0.21%**。[數學](../results/diamondhill-perf/rocm/qwen35-4b-self-distill/sft-profile/swiglu-lookup/qwen-lookup-swiglu-backward-256.json) · [FineWeb](../results/diamondhill-perf/rocm/qwen35-4b-self-distill/sft-profile/swiglu-lookup/qwen-lookup-swiglu-backward-1024.json) · [PyTorch SiLU 反向算式](https://github.com/pytorch/pytorch/blob/main/aten/src/ATen/native/cuda/ActivationSiluKernel.cu)

首輪 DP4 候選在初始化評估中建立了 inference tensor，後續反向無法保存該查表張量。修正查表初始化後，HIP 0／2 各以先評估、再前反向的順序重播。在兩次反序配對中，數學均慢約 **0.95%**，FineWeb 快 **0.22%–0.32%**，峰值配置分別少 **0.41／0.78 GiB**。兩種微批的路由、各路 loss 和全量參數梯度逐位元一致。[數學](../results/diamondhill-perf/rocm/qwen35-4b-self-distill/sft-profile/swiglu-lookup/eval-first/qwen-lookup-swiglu-backward-256.json) · [FineWeb](../results/diamondhill-perf/rocm/qwen35-4b-self-distill/sft-profile/swiglu-lookup/eval-first/qwen-lookup-swiglu-backward-1024.json)

在 HIP 0–3 的長批次 DP4 反序配對，每臂取 18 步中的後 16 步，均有 **363,648 輸入位置和 218,647 監督 token**。查表版的峰值保留顯存由 **56.80 降至 55.77 GiB/GCD**，峰值配置由 **56.29 降至 55.24 GiB/GCD**。兩次吞吐為 **4,141 → 4,030** 與 **4,171 → 4,127 位置/s**，慢 **2.69%／1.07%**。四臂的逐步指標、留出集、FLA 分派和末步抽樣權重雜湊一致。查表作為顯存取捨，吞吐配方沿用原 SwiGLU。[DP4 正反序及資料稽核](../results/diamondhill-perf/rocm/qwen35-4b-self-distill/sft-profile/swiglu-lookup/stress-dp4/summary.json)

### 綁定詞嵌入的梯度合流

另外在 HIP 6 核對綁定詞嵌入的 BF16 梯度合流。候選只對微批裡出現的 token 執行 embedding 反傳，然後將這些列加到詞表梯度的副本。副本按原本的密集加法處理未觸及列的負零。248,320×2,560 的完整結果在數學 B2／T192、FineWeb B1／T1024 對應形狀的四個合成測例均逐位元一致，含重複 token、padding 和負零。計入每次建立壓縮索引後，算子 **4.04–4.12 → 2.07–2.18 ms**。完整模型用相同 BF16 加總次序另做微批驗證。[固定形狀重播](../results/diamondhill-perf/rocm/qwen35-4b-self-distill/sft-profile/tied-embedding/operators.json) · [探針](../results/diamondhill-perf/qwen_sft_embedding_probe.py)

HIP 2／6 重播 Registered-v2 的數學 B2／T192 和 FineWeb B1／T1024，每臂取九次暖機後讀數。完整前反向兩次配對分別快 **0.78%／0.52%** 和 **0.26%／0.24%**。兩種形狀各有 **21 次**詞嵌入梯度合流，路由、監督位置、各路 loss 和所有參數梯度均逐位元一致。數學峰值配置多約 **1 MiB**，FineWeb 的配置峰值相同。已接四 GCD 的 16 步反序配對，核對首步同步梯度、參數與各 rank AdamW 分片。[數學微批](../results/diamondhill-perf/rocm/qwen35-4b-self-distill/sft-profile/tied-embedding/replay-192.json) · [FineWeb 微批](../results/diamondhill-perf/rocm/qwen35-4b-self-distill/sft-profile/tied-embedding/replay-1024.json)

HIP 4–7 的完整反序配對，各臂取 16 步中的後 14 步，工作量均為 **286,080 輸入位置、168,601 監督 token**。兩次吞吐為 **3,994 → 3,945（−1.24%）** 及 **4,019 → 3,965 位置/s（−1.34%）**。每個候選 rank 都發生 **144 次**詞嵌入梯度合流。首步同步梯度、更新後權重及各 rank AdamW 分片雜湊一致，逐步訓練、首尾留出、FLA 分派和末步抽樣權重亦一致。峰值保留顯存少 **22 MiB/GCD**。DP4 吞吐配方沿用密集梯度合流。[DP4 完整配對與稽核](../results/diamondhill-perf/rocm/qwen35-4b-self-distill/sft-profile/tied-embedding/dp4/summary.json)

### Writer 圖重播

在 RTX 4090 把 Writer 前反向擷取成圖，Reader 及詞表沿用 eager。數學 B2／T192 的四臂前反向中位數為 **261.85、206.68、206.10、254.87 ms**，均含全部三路。捕獲約用 **4.51 GiB** 額外配置顯存，兩份梯度稽核快照移到 CPU。圖重播與 eager 的路由、各路 loss 一致，抽樣梯度相對 L2 差 **1.07%**。重複 eager 也有 **416** 個梯度張量出現位元差，與圖重播比較的張量數相同。此測試尚未驗證數值等價或整步吞吐。[4090 重播](../results/diamondhill-perf/rocm/qwen35-4b-self-distill/sft-profile/graphed-writer/cuda-t192.json)

MI250 首輪用不同串流暖機和錄製，兩顆 GCD 都在 hipBLASLt 報捕獲錯誤 900。改為同一串流後，HIP 4 的數學 B2／T192 前反向為 **345.64 → 324.07** 及 **347.67 → 323.99 ms**，HIP 6 的 T256 為 **389.31 → 381.80** 及 **387.49 → 381.73 ms**。兩顆 GCD 的路由、各路 loss 和全部參數梯度逐位元一致。每種形狀單獨捕獲約配置 **4.51 GiB**，兩臂共用同一個持有圖的程序。這組只比較單微批前反向。[T192](../results/diamondhill-perf/rocm/qwen35-4b-self-distill/sft-profile/graphed-writer/mi250-t192.json) · [T256](../results/diamondhill-perf/rocm/qwen35-4b-self-distill/sft-profile/graphed-writer/mi250-t256.json) · [重播程式](../results/diamondhill-perf/rocm/qwen35-4b-self-distill/sft-single-gcd-profile.py)

用兩個不同的同形狀數學微批累積梯度，再對 Writer 參數做兩次原地 SGD 更新。兩個形狀在第一步的路由與各路 loss 一致，累積梯度和更新後的參數雜湊已有差異。RTX 4090 上的單線性層重現了覆寫現象，eager 梯度為 **6 → 21**，圖重播為 **6 → 30**，複製第一份梯度則回到 **6 → 21**。[T192 更新稽核](../results/diamondhill-perf/rocm/qwen35-4b-self-distill/sft-profile/graphed-writer/qwen-graphed-writer-updates-192.json) · [T256 更新稽核](../results/diamondhill-perf/rocm/qwen35-4b-self-distill/sft-profile/graphed-writer/qwen-graphed-writer-updates-256.json)

複製第一份梯度後，4B 兩個形狀的第一步路由、loss、累積梯度及更新後的 Writer 權重雜湊均一致。第二步只在第一個微批開始分歧。圖重播把新 token 複製到捕獲時的樣本張量，該張量原本與第一個微批共用儲存區。新版改用獨立 token 緩衝，並在稽核首尾核對兩個原始微批的雜湊。[T192 梯度保護稽核](../results/diamondhill-perf/rocm/qwen35-4b-self-distill/sft-profile/graphed-writer/qwen-graphed-writer-guarded-192.json) · [T256 梯度保護稽核](../results/diamondhill-perf/rocm/qwen35-4b-self-distill/sft-profile/graphed-writer/qwen-graphed-writer-guarded-256.json)

使用獨立 token 緩衝及梯度保護後，HIP 4／6 兩個形狀的兩次更新都核對通過，包含每次兩個相異微批的路由、三路 loss、全量累積梯度、更新後的 Writer 參數，以及稽核前後的輸入雜湊。這組使用單 GCD 的 Writer SGD 更新。修正版的計時另測，正式 DP4 仍須驗證。[T192 完整稽核](../results/diamondhill-perf/rocm/qwen35-4b-self-distill/sft-profile/graphed-writer/qwen-graphed-writer-guarded-private-192.json) · [T256 完整稽核](../results/diamondhill-perf/rocm/qwen35-4b-self-distill/sft-profile/graphed-writer/qwen-graphed-writer-guarded-private-256.json)

開啟兩項保護後，數學 T192 的單微批前反向為 **350.76 → 332.25** 及 **346.56 → 332.36 ms**，兩次快 **5.57%／4.27%**。T256 的兩次基線相差約 **9%**，兩次候選耗時接近，暫無穩定收益。兩種形狀都通過路由、各路 loss 和全量梯度的位元核對。DP4 短測只擷取 B2／T192，每 rank 保留一張圖。首步核對裁切後的完整同步梯度、更新後的模型參數和四份 FP32 AdamW 分片。計時從第三步開始，圖擷取成本另記。[T192 計時](../results/diamondhill-perf/rocm/qwen35-4b-self-distill/sft-profile/graphed-writer/qwen-graphed-writer-guarded-timing-192.json) · [T256 計時](../results/diamondhill-perf/rocm/qwen35-4b-self-distill/sft-profile/graphed-writer/qwen-graphed-writer-guarded-timing-256.json)

在 HIP 4–7 完整 Writer 圖的 DP4 四臂中，各取八步中的後六步，均處理 **120,832 輸入位置、71,210 監督 token**。兩次配對為 **3,892 → 3,786** 和 **3,961 → 3,776 位置/s**，慢 **2.71%／4.67%**。峰值保留顯存由 **54.75 升至 62.83 GiB/GCD**，每 rank 重播 **23–26 次**。首步完整同步梯度、參數及 AdamW 分片雜湊，逐步訓練曲線、首尾開發集及期末抽樣權重皆一致。正式訓練維持 eager Writer。[DP4 四臂完整稽核](../results/diamondhill-perf/rocm/qwen35-4b-self-distill/sft-profile/graphed-writer/dp4/summary.json)

在 HIP 0 只擷取 Writer blocks，把共用詞嵌入和 RoPE 準備留在 eager 路徑。B2／T192 在兩次更新中保有全量累積梯度和更新後權重的逐位元一致性。在相同形狀的單微批重播，圖配置量由 **4.51 降至 3.33 GiB**，約省去一份共用詞嵌入梯度的大小。兩次反序的完整前反向為 **349.56 → 330.69** 及 **354.02 → 330.26 ms**，兩次的路由、各路 loss 和全量梯度均逐位元一致。[更新稽核](../results/diamondhill-perf/rocm/qwen35-4b-self-distill/sft-profile/graphed-writer/qwen-graphed-blocks-updates-192.json) · [單微批反序計時](../results/diamondhill-perf/rocm/qwen35-4b-self-distill/sft-profile/graphed-writer/qwen-graphed-blocks-timing-192.json)

同時在 HIP 4–7 跑 SFT 配對測試期間，於另一張實體卡的 HIP 2 重播 B2／T256。每臂取七次暖機後的中位數，完整前反向為 **388.74 → 387.87（+0.23%）** 及 **388.23 → 387.88 ms（+0.09%）**。路由、各路 loss 與全量梯度逐位元一致。初次基線有一次前向超過 1.2 秒，該次屬數值稽核，計時使用另外四臂的暖機後讀數。T256 的差距小於每臂內的波動。[T256 原始讀數](../results/diamondhill-perf/rocm/qwen35-4b-self-distill/sft-profile/graphed-writer/qwen-graphed-blocks-timing-256.json)

只擷取 B2／T192 的 Writer blocks，在 HIP 4–7 做八步 DP4 反序配對，各取後六步的 **120,832 輸入位置、71,210 監督 token**。兩組為 **3,940 → 3,926（−0.34%）** 和 **3,928 → 3,892 位置/s（−0.92%）**。峰值保留顯存 **54.75 → 61.20 GiB/GCD**，每 rank 重播 **23–26 次**。計時排除約 **10.3–10.7 秒**的初次擷取。首步裁切後的完整同步梯度、更新參數及四份 AdamW 分片，與逐步指標、首尾開發集、期末抽樣權重均一致。正式 SFT 採用 eager Writer。[DP4 四臂稽核](../results/diamondhill-perf/rocm/qwen35-4b-self-distill/sft-profile/graphed-writer/blocks-dp4/summary.json)

### 4B FineWeb 的詞表分塊大小

用 HIP 4 重播 Registered-v2 的 B1／T1024 FineWeb 微批，兩臂都保留 DeltaNet 前向中間量及 25 項 GEMM 表。改用 768 或 1,024 個監督位置一塊，完整前反向分別由 **813.17–813.88 升到 817.71–817.75 ms**、**814.07–815.91 升到 818.59–819.00 ms**，峰值配置各增加 **0.72／1.18 GiB**。路由遮罩相同，總 loss 變動 **6.34e-5／1.19e-5**，抽樣梯度相對 L2 差 **0.59%／0.61%**。首輪每臂一個讀數時，兩個正序對照各出現一次約 1,050 ms 的離群值。重測的每臂取五次中位數，保留全部原始數值。正式配方維持 512 位置。[反序重播原始資料](../results/diamondhill-perf/rocm/qwen35-4b-self-distill/sft-profile/vocab-chunk/summary.json) · [重跑入口](../results/diamondhill-perf/rocm/qwen35-4b-self-distill/sft-single-gcd-profile.py)

### 短路徑分組 KL 的梯度寫回

保留原 248,320 詞的 CE、Top-64 和尾桶前向算式。反向由逐詞表機率和 Top-64／金標的稀疏修正直接寫出 BF16 梯度，沿用原 KL 截零遮罩。HIP 4 的首輪 Registered-v2 正反向重播中，數學 B2／T256 快 **0.83%／1.73%**，FineWeb B1／T1024 快 **0.96%／1.55%**。兩組均保留 DeltaNet 中間量與原 GEMM 表，路由遮罩、loss 及全部參數梯度逐位元一致。FineWeb 的峰值配置由 **20.96 降至 20.72 GiB**。[首輪原始配對](../results/diamondhill-perf/rocm/qwen35-4b-self-distill/sft-profile/sparse-short-kl/initial.json)

另以 32 組 CPU 輸入核對 KL 截零、金標出現在 Top-64，以及 Top-64 機率幾乎為一的情況。第一版先把密集梯度和金標梯度相加，再加 Top-64 修正，在 71,516,160 個 BF16 座標中有 10 個峰值樣本的座標異動。調整為先累加兩項稀疏梯度再加密集梯度後，這組 CPU 參考計算逐位元一致。[候選入口](../results/diamondhill-perf/qwen_sparse_kl_train_probe.py) · [GPU 梯度核心](../results/diamondhill-perf/qwen_sparse_kl_backward_probe.py)

修正版通過 MI250 的 16 組壓力測試，實際數學和 FineWeb 微批的路由、loss 和全部參數梯度也逐位元一致。完整前反向快 **0.11%–0.63%／0.75%–1.09%**，FineWeb 峰值配置由 **21.10 降至 20.86 GiB**。[壓力測試](../results/diamondhill-perf/rocm/qwen35-4b-self-distill/sft-profile/sparse-short-kl/dp4/stress.json) · [數學](../results/diamondhill-perf/rocm/qwen35-4b-self-distill/sft-profile/sparse-short-kl/dp4/math.json) · [FineWeb](../results/diamondhill-perf/rocm/qwen35-4b-self-distill/sft-profile/sparse-short-kl/dp4/fineweb.json)

HIP 4–7 以 `retained-short-kl` 跑八步反序配對，兩臂均使用保留中間量的 FLA。每臂取後六步，有 **120,832 輸入位置及 71,210 監督 token**。兩組吞吐為 **3,742 → 3,800（+1.55%）** 和 **3,771 → 3,776 位置/s（+0.15%）**。峰值保留顯存 **54.75 → 54.65 GiB/GCD**。訓練指標、初末開發集、期末抽樣權重雜湊及 FLA 分派均一致。兩組加速幅度存在波動，採單微批梯度全量比對和 DP4 短測作為正確性證據。[DP4 原始對照](../results/diamondhill-perf/rocm/qwen35-4b-self-distill/sft-profile/sparse-short-kl/dp4/summary.json) · [配對入口](../results/diamondhill-perf/rocm/qwen35-4b-self-distill/sft-pair.sh) · [稽核程式](../results/diamondhill-perf/rocm/qwen35-4b-self-distill/sft-sparse-kl-audit.py)

在 HIP 4–7 跑 SFT 壓力測試期間，使用另一張 MI250 的 HIP 0 重播數學 B2／T256 和 FineWeb B1／T1024。對照與候選均預建監督位置索引、停用長序列中段重算。各臂取五個暖機後讀數中位數。稀疏 KL 反向使數學前反向快 **0.49%／0.69%**，FineWeb 快 **1.54%／1.52%**，後者峰值配置由 **25.23 降至 24.99 GiB**。兩種微批的路由、loss 和全部參數梯度逐位元一致。整步收益需在相同配方下另量。[數學](../results/diamondhill-perf/rocm/qwen35-4b-self-distill/sft-profile/sparse-short-kl/prebuilt-indices/math-hip0.json) · [FineWeb](../results/diamondhill-perf/rocm/qwen35-4b-self-distill/sft-profile/sparse-short-kl/prebuilt-indices/fineweb-hip0.json)
