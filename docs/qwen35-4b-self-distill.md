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

### 固定路由的卷積重播

異常批次的壓縮路徑有 218 與 176 個位置，實際中段卷積的矩形長度為 218。以原版卷積、分路投影為基準，單換合併投影的抽樣梯度相對 L2 差為 3.01%，單換 FLA 卷積為 55.28%，兩者都換為 54.78%。切出 L17 與 L29 的五次呼叫並使用相同的前向輸入和上游梯度時，隔離的輸出及輸入梯度相對 L2 差皆低於 0.000001，權重梯度差最大 0.000015。L29 三路共用權重的梯度差小於 0.000001。把上游梯度轉為連續佈局後結論相同。

另以長度 1、2、3、4、65、67 的變長批次驗證序列隔離。前向與輸入梯度逐元素一致，逐段注入上游梯度時，其他序列的輸入梯度皆為零。兩種實作的跨序列歸約順序不同，BF16 權重梯度的相對 L2 差為 0.393%。這些檢查涵蓋了已重播的中段與尾段卷積。[固定路由的卷積紀錄](../results/diamondhill-perf/rocm/qwen35-4b-self-distill/conv-audit/fixed-route.json)

固定教師的卷積實作後，僅替換學生 Writer、中段或尾段，抽樣梯度差分別為 **57.35%、3.33%、1.37%**。學生全路徑取 FLA 前向值和原版卷積反向時，差值為 **56.14%**。保留原版前向、使用 FLA 反向圖時，loss 等於參照值，梯度差降為 **0.68%**。在這個異常批次上，差異主要跟隨 Writer 的前向值。[逐段及前反向對照](../results/diamondhill-perf/rocm/qwen35-4b-self-distill/conv-audit/localize.json)

以原版 BF16 卷積前向及 SiLU，搭配 FLA 的線性卷積反向，六次交錯重播的前反向中位數為 **829.3 → 780.2 ms（1.063×）**。每次 loss 與參照完全一致，抽樣梯度相對 L2 差為 0.70%。此量測固定路由，僅含單 GCD 的正反向。[單 GCD 交錯重播](../results/diamondhill-perf/rocm/qwen35-4b-self-distill/conv-audit/hybrid.json)

正式 SFT 佔用 HIP 0–3 時，HIP 4–7 以原版、混合、混合、原版的順序各跑八次更新。每次更新含八個 B2 數學微批和一個 B1／T1024 FineWeb 微批，前三步暖機。兩組相鄰對照的輸入吞吐為 **2,719 → 2,994** 及 **3,288 → 3,658 位置/s**，分別提升 **10.1% 與 11.3%**。峰值保留顯存約 53.6 GiB。兩組對照的首步 CE 相同，後續數學交錯路徑 CE 的最大差為 0.01143 nats，期末抽樣權重雜湊不同。混合卷積尚需較長的開發集配對驗證，目前仍為調優候選。[DP4 同卡反序對照](../results/diamondhill-perf/rocm/qwen35-4b-self-distill/conv-sft-dp4/summary.json)

`sft-pair.sh 4,5,6,7 conv-hybrid-subval` 以完整 Registered-v2 資料順序各跑 256 步，涵蓋第 200 步後開始混用路由頭決定走深 token 的階段。使用 `--benchmark-eval` 在計時區間前後評估 300 筆數學題及 32 列 FineWeb，丟棄前 25 步的計時，兩臂的 cosine 學習率均按 256 步排程。[配對入口](../results/diamondhill-perf/rocm/qwen35-4b-self-distill/sft-pair.sh)

混合卷積臂已完成。第 26–256 步共計 **4,671,744 輸入位置、2,705,975 監督 token**，用時 1,198.79 秒，吞吐 **3,897 輸入位置/s、2,257 監督 tok/s**，峰值保留 **55.28 GiB/GCD**。用資料排程獨立重建的兩項計數皆與 benchmark 寫出的值相同。終點數學深／交錯路徑 CE 分別為 **0.223531／0.275438**，FineWeb CE 為 **2.296489**。原版卷積臂已在同一組 GCD 接續啟動。[混合卷積臂與計時稽核](../results/diamondhill-perf/rocm/qwen35-4b-self-distill/conv-subval-dp4/hybrid/)

### 重用選路的詞表投影

`--reuse-oracle-kl` 讓尚在用教師 KL 選路的批次直接讀取深／淺路徑的訓練 KL，因此可省去用解碼位置重算的兩組詞表投影。CPU 小模型的 oracle 路徑把前向線性運算呼叫從 16 次減至 10 次，選路遮罩、loss 及路由 loss 均一致，最大梯度絕對差為 `4.77e-7`。同時核對了詞表 checkpoint、沒有解碼位置及線上路由三種情況。此旗標仍待實際 BF16 批次比較，因為訓練 KL 的分塊與只投影解碼位置時的分塊可能觸發不同 GEMM 解法。[SFT 入口](../qwen_native_skip_sft.py) · [同卡配對入口](../results/diamondhill-perf/rocm/qwen35-4b-self-distill/sft-pair.sh)

卷積配對釋放 GCD 後，`oracle-kl-audit` 先在一顆 GCD 以相同深／淺 BF16 特徵比對第一個正式更新的 32 個數學微批和四列 FineWeb 遮罩。接著 `oracle-kl` 以 HIP 4–7 依序跑原版、重用、重用、原版，各 12 步並排除前三步暖機。兩次啟動都重新檢查 GCD 使用狀況。[遮罩稽核程式](../results/diamondhill-perf/rocm/qwen35-4b-self-distill/oracle-kl-audit.py) · [接續腳本](../results/diamondhill-perf/rocm/qwen35-4b-self-distill/run-oracle-after-conv.sh)

### 正式批次的計數與對齊

從 Registered-v2 的種子及資料順序重建 492 步，累計 **9,954,688** 個輸入位置，每步的第 10／50／90 百分位為 **18,176／20,096／22,528**。重建的監督 token 數與當時已寫出的 22 個正式日誌點一致。數學對齊由 64 改成 32，輸入位置降至 **9,445,824（少 5.11%）**，數學長度種類由 9 增至 18。以實際的 15,744 個 rank 微批核對，移除的 508,864 個位置皆為右側 padding，其餘 token、標籤及 prompt mask 逐元素一致。GPU 需另量固定監督 token 數的步時及 CE，才能判定形狀變化的收益。候選入口為 `math-padding`。[資料重建與稽核紀錄](../results/diamondhill-perf/rocm/qwen35-4b-self-distill/workload/)

`--precompute-batch-counts` 直接從共用排程求解碼與監督標籤數。動態 DP4 每次更新少八次路由計數 all-gather 和一次監督計數 all-reduce。所有 **3,936 個**全域數學微批皆與實際標籤遮罩吻合。CPU 四 rank Gloo 的不等長、個別空 rank、全空三組重播，路由 loss 與梯度均逐位元一致。候選入口為 `batch-counts`。[重跑配方](../results/diamondhill-perf/rocm/qwen35-4b-self-distill/sft-pair.sh)

第 31–150 步的跨卡長跑觀察，正式組和混合卷積組處理相同的 **2,434,560** 個輸入位置，分別為 **3,609** 和 **3,858 位置/s**。觀測區間位於暖機之後、首輪中點開發集評估之前。兩組使用不一樣的 GCD 組及學習率排程，核准混合卷積仍以 HIP 4–7 的同卡 256 步配對為準。[逐段步時](../results/diamondhill-perf/rocm/qwen35-4b-self-distill/workload/qwen35-4b-conv-long-progress-20261203t175210z/comparison.json)

在同一次更新內依長度配對兩個數學微批。每 rank 合併後最多 1,024 個位置時，492 步內可合併 **1,325 對**，數學微批由 3,936 降至 2,611，整輪輸入位置增加 **1.65%**。單 GCD 的 `writer-batching` 已選出真實的 192＋256 及 256＋256 形狀，用相同的上游梯度比對 Writer 正反向。整步訓練收益與 BF16 梯度一致性仍待實機量測。[配對工作量](../results/diamondhill-perf/rocm/qwen35-4b-self-distill/workload/qwen35-4b-sft-work-20261203t174542z/pair-work.json) · [Writer 重播程式](../results/diamondhill-perf/rocm/qwen35-4b-self-distill/writer-batching.py)

KL 重用作業結束後，先在 HIP 4 跑 Writer 正反向，再用 HIP 4–7 依序跑原版、32 對齊、預算計數、預算計數、32 對齊、原版。各臂 12 步、前三步暖機。這組只以監督 token 數或更新數比較 32 對齊的吞吐，實際輸入位置另外記錄。兩個階段各自檢查空閒 GCD。[接續腳本](../results/diamondhill-perf/rocm/qwen35-4b-self-distill/run-after-oracle.sh)
