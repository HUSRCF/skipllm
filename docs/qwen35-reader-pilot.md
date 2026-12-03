# Qwen3.5-0.8B 共享 KV 雙路徑蒸餾 Pilot

使用 Qwen3.5-0.8B 的指令權重熱啟動。保留 L1–L12 的原生混合 Writer，將 L12 完整注意力產生的兩個 256 維 KV 頭交給後段 Reader。15 層路徑保留 Writer 和尾三層，24 層路徑另執行九個中段 Reader。固定 18 層對照使用相同 Writer 和尾段，保留原教師 L15、L17、L19 的三個中段槽位。[模型實作](../native_reader_qwen35.py) · [Qwen 官方模型設定](https://huggingface.co/Qwen/Qwen3.5-0.8B/raw/main/config.json)

Reader 的 FFN 和兩個殘差正規化由各自教師層複製。原完整注意力層保留 Q、門控、Q 正規化和 O 投影。原 Gated DeltaNet 槽位以最近完整注意力層的 Q 形狀和權重起步，O 投影從零開始。Writer 的 `h12` 和共享 KV 每批只算一次，兩路各自通過尾段，Reader 不更新快取。

## Pilot 配方

使用兩份已備妥的 FineWeb 語料，各取 1.28 億訓練 token，固定長度 512，另留 512 列開發資料。以文件雜湊分開訓練和開發並去除跨來源的同文。各臂使用相同的資料排列。蒸餾分塊計算詞表投影，以 Top-64 和尾桶做學生到教師的分組 KL，其中尾桶使用全詞表正規化。每條路徑的損失是 `.7 KL + .3 CE`，短路徑權重在深路徑前 50 步之後用 100 步升至 `.25`。初始路由頭在凍結梯度的 `h12` 上預測正向 CE 收益，開發集記錄 Spearman 及前四分之一高收益 token 召回。[資料清單](../results/qwen35-08b-retrofit/reader-pilot-preflight/data-manifest.json) · [資料入口](../qwen35_reader_pack.py) · [蒸餾入口](../native_reader_qwen35_pilot.py)

DiamondHill 的配對 pilot 訓練上限為 **7 小時**。各組保留週期性開發集評估與最近的模型、AdamW 狀態和步數。相同參數可從 checkpoint 恢復資料順序。這輪以實際吞吐和完成 token 數回報，主要檢查深、短兩路 CE 是否可恢復，以及可否在穩定訓練後讀出正向深度收益。

## 啟動前已驗證的路徑

- RTX 4090 上，Writer L12 的輸出與原生權重逐值相同。在相同 token 上分別走短、深路徑後快取逐值相同，下一 token 走深路徑的 logits 也逐值相同。
- 本機雙路徑、固定 18 層和 DP2 均完成前反向更新。動態組在同一份小開發樣本上的深路徑 CE 由 10.24 降至第 6 步的 5.61，短路徑由 11.60 降至 7.52。第 4 步的 checkpoint 已實際續跑至第 6 步。這份小樣本的教師 Top-64 質量約 88.9%，其餘質量用尾桶表示。[單卡動態](../results/qwen35-08b-retrofit/reader-pilot-preflight/cuda-dynamic/done.json) · [固定 18 層](../results/qwen35-08b-retrofit/reader-pilot-preflight/cuda-static18/done.json) · [DP2](../results/qwen35-08b-retrofit/reader-pilot-preflight/cuda-dp2/done.json)
- X570 的 R9700 在 ROCm 7.2 已通過原生 `fla.ops.gated_delta_rule.chunk` 的 512-token 蒸餾短測。前反向梯度非零且有限，峰值 PyTorch 保留顯存 14.71 GiB。含冷啟動的首步約 49 秒，後兩步約 0.36–0.39 秒。[ROCm 設定](../results/qwen35-08b-retrofit/reader-pilot-preflight/rocm-x570/design.json) · [ROCm 步進原始資料](../results/qwen35-08b-retrofit/reader-pilot-preflight/rocm-x570/curve.jsonl)
- X570 的 batch 1 驗了實際探針入口。對同一 token 以兩個閾值各走一條路徑，快取一致，下一 token 走深路徑的 logits 逐值相同。

## 晚間執行

### DiamondHill 配對 Pilot

DiamondHill 恢復後，在 ROCm 7.14 和獨立的 FLA 0.6.0 路徑完成兩組各四個 GCD 的短測。在這個 Transformers 版本中，GDN 透過模組函式呼叫 kernel，訓練入口兼容這個介面和 X570 的層屬性介面。兩組都使用原生 FLA。暖機後短測的動態／固定 18 層為 **6.56k／8.84k tok/s**，峰值保留顯存約 **21.0／18.7 GiB** 每卡。[動態預檢](../results/qwen35-08b-retrofit/reader-pilot-mi250/preflight-dynamic/curve.jsonl) · [固定 18 層預檢](../results/qwen35-08b-retrofit/reader-pilot-mi250/preflight-static18/curve.jsonl)

兩組在 `DiamondHill:/media/PM4500/skipllm/qwen35-reader-pilot/pilot-mi250-fla-7h` 從同一教師、同一資料排列開始。動態 15↔24 使用 GCD 0–3，固定 18 層用 GCD 4–7。每組目標 **36,864 步、150,994,944 tokens**，每步涵蓋 4,096 tokens，各設 25,200 秒上限。若先觸及時間上限，學習曲線使用兩組已共同完成的 token 位置。[配對執行參數](../results/qwen35-08b-retrofit/reader-pilot-mi250/plan.json)

啟動後實測，動態組到第 256 步，短路徑權重升至 0.25，累計吞吐為 6.43k tok/s。固定 18 層到第 320 步，累計吞吐為 8.37k tok/s。兩組持續寫入訓練記錄。[啟動後快照](../results/qwen35-08b-retrofit/reader-pilot-mi250/progress.json)

### 本機共享 KV 恢復期對照

本機兩組都從相同指令權重熱啟動 15↔24 層模型。GPU 1 在 50 個深路徑步之後加入短路徑，GPU 3 在 5,120 步之後加入。兩組都用 100 步把短路徑權重升至 0.25，探針隨短路徑開始訓練。學生主幹自第一步更新，採用相同的資料順序、`1e-4` 峰值學習率、每批 2 列及 4 次梯度累積。[本機配對參數](../results/qwen35-08b-retrofit/reader-pilot-local/plan.json)

每組目標 **34,816 步、142,606,336 tokens**，以 **14 小時**為訓練上限。每 512 步在相同的 8,192 個開發 token 上比較深、短路徑 CE 與探針的 Spearman 和前 25% 召回率。每 1,024 步原子更新續訓檔。單卡雙路徑預檢使用 FLA 0.6.0，暖機後約 **3.18k tok/s**，峰值保留顯存 **18.58 GiB**，以此估計雙路徑訓練約 12.5 小時。[CUDA 預檢曲線](../results/qwen35-08b-retrofit/reader-pilot-local/preflight/curve.jsonl) · [50 步組](../results/qwen35-08b-retrofit/reader-pilot-local/short-warmup/curve.jsonl) · [5,120 步組](../results/qwen35-08b-retrofit/reader-pilot-local/long-warmup/curve.jsonl)

### X570 先導

DiamondHill 的 SSH 逾時期間，先在空閒的 X570 R9700 啟動原生 FLA 單卡 pilot。遠端目錄是 `X570:/media/990Pro/skipllmDATA/qwen35-reader-pilot/pilot-7h-dynamic-rocm`。原訓練上限 25,200 秒，序列 512、微批次 1，詞表投影每塊 128 個 token。每 512 步評估，每 2,048 步原子更新 `resume.pt`。

| 保留開發集 | 第 0 步 | 第 512 步 | 第 2,048 步 |
|---|---:|---:|---:|
| 深路徑 CE | 9.836 | 5.359 | 5.176 |
| 短路徑 CE | 10.868 | 5.412 | 5.233 |
| 教師 CE | 2.777 | 2.777 | 2.777 |
| 深度收益 Spearman | 0.053 | 0.162 | 0.158 |
| 前 25% 高收益 token 召回 | 27.9% | 36.9% | 37.9% |

雙路徑權重已升至 0.25，第 2,048 步寫出首份完整續訓檔。約第 2,400 步的實際累計吞吐為 1.37k tok/s，PyTorch 峰值保留顯存 14.71 GiB。[啟動設定](../results/qwen35-08b-retrofit/reader-pilot-x570/design.json) · [第 0 步](../results/qwen35-08b-retrofit/reader-pilot-x570/dev-step-0.json) · [第 512 步](../results/qwen35-08b-retrofit/reader-pilot-x570/dev-step-512.json) · [第 2,048 步](../results/qwen35-08b-retrofit/reader-pilot-x570/dev-step-2048.json)

DiamondHill 兩臂穩定更新後，X570 保留第 6,144 步、3,145,728 tokens 的完整續訓檔，停止先導作業並釋放顯卡。[交接記錄](../results/qwen35-08b-retrofit/reader-pilot-x570/handoff.json) · [X570 第 6,144 步開發讀數](../results/qwen35-08b-retrofit/reader-pilot-x570/dev-step-6144.json)

## 兩地回收結果

DiamondHill 兩組均完成 **150,994,944 tokens**。固定開發樣本上，動態模型 24 層路徑 CE 為 **3.517**，15 層路徑為 **3.612**，固定 18 層為 **3.532**，原教師為 **2.777**，單位為 nats/token。動態與固定組耗時 **6.51／4.84 小時**，每組各用 4 個 GCD。[動態終點](../results/qwen35-08b-retrofit/reader-pilot-mi250/dynamic/done.json) · [固定 18 層終點](../results/qwen35-08b-retrofit/reader-pilot-mi250/static18/done.json)

使用開發資料中原評估面板以外的列，以 65,536 tokens 校準門檻，再在另外 188,416 tokens 上評估。固定 18 層的 CE 為 **3.4328**。探針以 **33.56%** 的 token 走深，平均 **18.02 層**，CE 為 **3.4357**。同深率隨機對照的期望 CE 為 **3.4646**，用正確下一 token 算出逐 token 收益的事後參照可到 **3.3120**。原先的 19% 是相對於此事後參照的改善比例。當平均深度降至 17.73 層，探針 CE 為 3.4398。[路由審計程式](../results/qwen35-08b-retrofit/reader-pilot-mi250/audit-route.py) · [完整審計結果](../results/qwen35-08b-retrofit/reader-pilot-mi250/route-audit/audit.json)

本機第 17,408 步是回收當下的共同評估點，涵蓋 **71,303,168 tokens**。先行 50／5,120 步兩組的深路徑 CE 為 **3.6017／3.6047**，短路徑為 **3.7043／3.7170**。最近八個共同評估點，較長恢復期的深／短 CE 平均高 **0.0013／0.0144** nats。兩組繼續訓練，回收時距目標約 **6.15／5.66 小時**。[本機讀數與進度](../results/qwen35-08b-retrofit/reader-pilot-local/readout.json)

## 早停與終點補查

本機兩組提前停止。50／5,120 步組分別保留第 17,408／19,456 步的完整續訓檔。最後共同評估點第 17,920 步涵蓋 7,340 萬 tokens。最近八點的長恢復組深／短路徑 CE 差為 −0.0017／+0.0114 nats。[早停記錄](../results/qwen35-08b-retrofit/reader-pilot-local/early-stop.json)

### 教師分布與凍結探針

用 DiamondHill 的同終點權重在 4090 以 248,320 詞的完整教師分布重算每個前綴的期望深度收益。排序目標是教師到短／深路徑的 KL 差。188,416 token 審計集的全深／全短 CE 為 **3.3998／3.4974**，固定 18 層為 **3.4328**。以下路由使用同一深率 **33.55%**，實際 CE 用保留的正確 token 評分。[補充審計](../results/qwen35-08b-retrofit/reader-pilot-mi250/followup/teacher-audit.json)

| 路由 | 實際 CE | 教師期望 CE |
| --- | ---: | ---: |
| 隨機期望 | 3.4646 | 3.2240 |
| 原探針 | 3.4356 | 3.2022 |
| 教師期望收益排序 | 3.4041 | 3.1612 |
| 事後正確 token 收益排序 | 3.3120 | 3.1924 |

原探針以實際 CE 計算取得教師排序相對隨機改善的 **47.9%**，以教師期望 CE 計算為 **34.7%**。教師排序以教師的條件分布為參考，深率固定。原探針的訓練目標是正向單標籤 CE 收益。凍結主幹後，以相同特徵比較硬標籤、教師期望收益的有號及正值版本。冷啟用 524,288 tokens，從原探針熱啟用 2,097,152 tokens。約 18.00 層下，原探針 CE **3.4359**，教師目標的最佳冷啟／熱啟結果 **3.4422／3.4363**。[診斷入口](../native_reader_qwen35_pilot_diagnostics.py) · [熱啟重訓結果](../results/qwen35-08b-retrofit/reader-pilot-mi250/followup/warm-start/teacher-audit.json)

### 深度差與 4090 等延遲點

以共同開發集的固定 18 層減全深 24 層 CE 衡量淨空，5,033 萬、1.007 億和 1.510 億 token 處依序是 **0.0299、0.0430、0.0158** nats。最後約 5,033 萬 token 的線性擬合斜率為全深 **−0.0623**、固定 **−0.0601** nats／億 tokens。[差距曲線](../results/qwen35-08b-retrofit/reader-pilot-mi250/followup/ce-gap.json)

同一對終點權重用 eager BF16、128-token 提示與 48-token 貪婪生成，在 4090 交錯計時。12 題的原探針掃描插值得到等延遲 **17.78 層**。另 36 題複測得到 **17.77 層**，固定 18 層 **940.8 ms**，原探針在平均 **17.44／18.14 層**各用 **928.6／954.5 ms**。等延遲點依賴實際生成的深率，開發資料上校準的深率會隨生成分布變動。36 題的配對 bootstrap 保留在比較檔。[12 題掃描](../results/qwen35-08b-retrofit/reader-pilot-mi250/followup/batch1-timing.json) · [36 題複測](../results/qwen35-08b-retrofit/reader-pilot-mi250/followup/latency-refine/batch1-timing.json) · [配對時差](../results/qwen35-08b-retrofit/reader-pilot-mi250/followup/timing-comparison.json)

### DiamondHill DP4 Profile

長跑吞吐 **6.44k／8.66k tok/s** 為動態／固定各 4 GCD 的整組速度。動態每十億 tokens 約 43.1 小時。用動態終點權重暖機後的 DP4 測得 **6.47k tok/s**，**633 ms／步**。GPU 事件分段的中位數為反傳含 RCCL **411 ms**，詞表投影前向及重算／反向 **67.8／38.6 ms**，FLA chunk 前向／反向 **76.7／10.1 ms**，資料搬移 **0.19 ms**。獨立暖快取 CPU 批次讀取約 **0.013 ms／microbatch**。詞表與 FLA 區段嵌在較大的前反向區段中。Kineto 的 DP4 trace 卡在非同步事件等待，改用 stream events 和 autograd hooks 讀數。[Profile 入口](../native_reader_qwen35_pilot_profile.py) · [DP4 分段](../results/qwen35-08b-retrofit/reader-pilot-mi250/followup/dp4-profile/autograd/profile-final.json)

## 十億 token 對決

### 路由預檢

凍結 1.51 億 token 的終點主幹，以 1,048,576 tokens 擬合 L10–L14 同規格探針。訓練目標為全詞表教師期望收益，BCE 標籤依訓練分位數劃分，權重用收益與該邊界之距離。固定平均 **17.77 層**時，原探針 CE **3.4391**，從原探針初始化的 L12 加權 BCE 為 **3.4404**，固定 18 層為 **3.4328**。冷啟加權 BCE 的 L12／L13 訓練 Spearman 為 **0.371／0.377**，開發審計為 **0.280／0.282**。L10–L14 的完整分數在審計檔。[探針程式](../native_reader_qwen35_route_boundary.py) · [探針結果](../results/qwen35-08b-retrofit/reader-pilot-mi250/scale-preflight/route-boundary.json)

在相同平均 17.77 層預算，15↔24 層的教師期望排序用 **30.78%** 深率得到 **3.4070** CE。將 L13 納入共享層，實際執行凍結的 16 層短路徑，深率 **22.12%** 時教師排序得到 **3.4190**，L13 加權 BCE 為 **3.4544**。兩個教師排序都以未見實現標籤的教師分布計算，凍結的 16 層組使用原本為 15 層接口訓練的尾段。[兩路 oracle 與探針](../results/qwen35-08b-retrofit/reader-pilot-mi250/scale-preflight/route-boundary.json)

兩份評估都取自同一份長度 512 的開發集。原樣本為兩種語料各 8 列，審計分別為 187／181 列。4090 同裝置重算的深度差為 **0.0147／0.0330** nats。審計按 8／8 重新加權仍為 **0.0331**。審計內等比例抽 16 列的分布區間為 **0.0113–0.0544**，有 **4.7%** 的抽樣落在原樣本讀數以下。先導訓練在前 50 步升 LR 後維持 `1e-4`，短路權重升至 `0.25` 後維持至終點，末段讀數屬於這個固定排程。[面板抽樣核對](../results/qwen35-08b-retrofit/reader-pilot-mi250/scale-preflight/route-boundary.json) · [排程實作](../native_reader_qwen35_pilot.py)

### DP4 配方與啟動

同機 DP4 速度複測從 **6.48k** 提到 **17.49k token/s**。每 GCD 微批 8 列，對應 4,096 tokens，詞表分塊 512，直接保留詞表反向所需張量。B4 加兩次累積時，同形狀編譯把 **16.29k** 提到 **17.30k**。正式採用前者的 eager B8。實際配方兩臂同時預檢的速度為 **17.57k／23.51k token/s**，峰值保留顯存 **36.7／27.7 GiB**。對齊原始分塊 128 且重算的參照，兩臂最大 loss 偏差 **1.36e-5**，抽樣梯度相對 L2 偏差 **0.47%–0.70%**。四個動態 rank 的路由 loss 均對 Writer 投影產生非零梯度。拓撲讀數確認每組 DP4 由兩張 MI250 的四個 GCD 組成。[調速入口](../native_reader_qwen35_pilot_speed.py) · [動態數值對齊](../results/qwen35-08b-retrofit/reader-pilot-mi250/scale-preflight/speed/formal-dynamic.json) · [固定數值對齊](../results/qwen35-08b-retrofit/reader-pilot-mi250/scale-preflight/speed/formal-static18.json)

正式配對在 `DiamondHill:/media/PM4500/skipllm/qwen35-reader-pilot/train-1b-pair` 啟動。每臂從相同 Qwen3.5-0.8B 指令權重改造，跑 **1,006,632,960 tokens、61,440 步**。兩種 FineWeb 語料各 983,040 列，兩臂用同一排列跑完一遍。動態走 GCD 0–3，固定走 GCD 4–7。動態沿用 L12 路由及 50 步深路徑先行，100 步升短路權重至 0.25，最後 12% 線性降至 0.125。加權 Top-31% 輔助 loss 的權重為 0.05，梯度回傳 Writer，標籤以 Top-64 加尾桶的教師到學生 KL 差計算。兩臂維持同一個 128 列開發面板，每 1,024 步評估並原子更新續訓檔，訓練上限 24 小時。[資料雜湊](../results/qwen35-08b-retrofit/reader-pilot-mi250/scale-preflight/data-1b.sha256) · [啟動參數](../results/qwen35-08b-retrofit/reader-pilot-mi250/scale-1b/plan.json) · [步進快照](../results/qwen35-08b-retrofit/reader-pilot-mi250/scale-1b/launch-progress.json)

終點評估程序在本機等兩臂都完成並核對匯出的權重。聯訓頭與凍結 L12 重擬合頭使用同一批開發資料，重擬合沿用先導的 2,048 列及全詞表教師期望收益。先在 FineWeb 校準集，以 4090 GPU 1 的固定 18 層延遲和 17.77 層為限制，從合格組合中選校準 CE 最低的探針及全域門檻。再用 188,416 token 審計集、同卡另題交錯計時及問答資料讀取鎖定後的結果。兩個頭的 Spearman 和等層數審計 CE 同時寫入結果。[評測入口](../native_reader_qwen35_scale_eval.py) · [評測排程](../results/qwen35-08b-retrofit/reader-pilot-mi250/scale-1b/evaluation-launch.json)

PopQA 閉卷與 SQuAD v1.1 抽取各 256 題，沿用 FineWeb 鎖定的同一頭和門檻。教師、固定與動態模型都用四個純文字短答示例，生成遇換行即停。64 題摸底集上，固定 18 層的 SQuAD EM 從 0 升到 26 題，教師答對 49 題。PopQA 固定 18 層與教師只答對 4 與 3 題，因此正式比較以標準答案的 teacher-forced bits/answer 為主，並列 EM、F1、配對信賴區間及教師答對子集的保留率。兩組正式題號與原排程逐題相同。動態路由逐 token 記錄走深，分別統計命中答案別名、命中輸出中在答案外的位置、未命中輸出及結束符號。標準答案區間另有 teacher-forced 路由率。[SQuAD 摸底](../results/qwen35-08b-retrofit/reader-pilot-mi250/scale-1b/preliminary-eval/squad-plain-four-shot.json) · [PopQA 摸底](../results/qwen35-08b-retrofit/reader-pilot-mi250/scale-1b/preliminary-eval/popqa-plain-four-shot.json) · [正式題號驗證](../results/qwen35-08b-retrofit/reader-pilot-mi250/scale-1b/preliminary-eval/formal-qa-ids-check.json) · [PopQA 原始資料](https://github.com/AlexTMallen/adaptive-retrieval) · [SQuAD 原始資料](https://rajpurkar.github.io/SQuAD-explorer/)

Qwen 與 web250m 共用 ARC-Easy、PIQA、HellaSwag 和 LAMBADA 的純文字提示及計分。各動態模型在四項基準沿用自己的 FineWeb 開發集門檻及選定路由頭。LAMBADA 另計末尾目標詞及前文的逐 token 走深率，按預測下一 token 的位置分組。多選題並列總 NLL、字元數正規化及 UTF-8 位元組數正規化。web250m 固定 26 層在 ARC-Easy 開發集 570 題中，分別答對 315、246、246 題，這批選項的兩種長度計數相同。[路由試跑](../results/qwen35-08b-retrofit/reader-pilot-mi250/scale-1b/preliminary-eval/lambada-style-smoke.json) · [ARC-Easy 長度複核](../results/native-reader/web250m/preliminary-eval/static26-dev-length-audit.json) · [lm-eval 計分原始碼](https://github.com/EleutherAI/lm-evaluation-harness/blob/main/lm_eval/api/task.py#L1379-L1399)

## 離線 CoT 蒸餾

訓練入口依 `--data` 的 manifest 選擇 mmap 路徑。快取是唯讀的，格式欄位為 `qwen35-cached-top64-v1`。例如 `{"format":"qwen35-cached-top64-v1","context":512,"splits":{"train":["train-000","train-001"],"dev":["dev-000"]}}`。陣列使用 little-endian NumPy `.npy`，教師端可逐分片用 `numpy.lib.format.open_memmap` 寫入。[讀取器](../native_reader_qwen35_cached.py)

| 每個分片的檔案 | 形狀與型別 |
| --- | --- |
| `tokens.npy` | `[rows, context+1]`，int32 |
| `prompt_lengths.npy`、`valid_lengths.npy` | 各 `[rows]`，int32 |
| `row_offsets.npy` | `[rows+1]`，int64，從 0 到該分片所有有效位置數 |
| `teacher_ids.npy` | `[targets, 64]`，int32 |
| `teacher_logp.npy` | `[targets, 65]`，float32，末欄是 Top-64 之外的合計 log 機率 |

每列教師資料依預測順序對齊 `tokens[prompt_length:valid_length]`，含 EOS。教師機率在寫入前按全詞表正規化，Top-64 ID 不重複，各欄 log 機率需有限。讀取器以行偏移取出相應教師資料並整理成 pinned batch，模型由原序列右移取得金標。每次更新先加總本 rank 所有累積微批的有效位置數，再作全域歸約。FP32 DDP 平均梯度前，各微批的平均 loss 乘以「本微批有效位置數 × rank 數 ÷ 全域有效位置數」。動態組的路由目標沿用本微批內的加權 Top-31% 判準，只使用有效解答位置。

新跑次由 `--init-weights` 載入對應 `dynamic` 或 `static18` 的 scale-1b 學生，並建立新的 AdamW 狀態。已有 `resume.pt` 時由同目錄接續模型與 AdamW。離線預設使用 1,536 有效位置分塊、動態列數編譯和短深兩路合併詞表投影。動態路由依教師期望 KL 差訓練，梯度回傳 Writer。`--deep-warmup 0` 可在接續時直接使用兩條路徑。教師模型在 CPU 上提供學生初始化所需的架構，訓練期間的分布目標取自快取。[訓練入口](../native_reader_qwen35_pilot.py)

`qwen_math_cot_cache.py` 已用 Qwen3.5-9B 實際產生 BF16 教師快取。輸入為已驗證的解答 JSONL，包含 `partition`、`id`、`student_prompt` 和 `completion`。打分前核對師生詞表及 EOS／PAD，並檢查訓練與開發題號互斥。只在解答位置做詞表投影，以 FP32 計算 Top-64 和尾桶的 log 機率。Round 2 的 320 條 train 解答用於效能驗證，正式 v2 快取仍待交接。[教師打分入口](../qwen_math_cot_cache.py) · [樣本選取](../results/diamondhill-perf/rocm/parity-qwen-cot-real/inputs/slice.json) · [教師分布核對](../results/diamondhill-perf/rocm/parity-qwen-cot-real/cache/teacher-audit.json)

固定上下文寬度是預設。`--cached-trim-multiple 128` 依每個微批最長的有效列向上取整，只裁右側 padding，並同步重算解答位置索引。監控可以分開讀 `supervised_tokens_since_start` 與 `computed_input_tokens_since_start`，兩者按全域 rank 加總。裁切改變了 BF16 計算形狀，在實測有小幅梯度差，建議當成獨立配置比較。[重跑入口](../results/diamondhill-perf/rocm/parity-qwen-cot-real/reproduce.sh) · [配對吞吐](../results/diamondhill-perf/rocm/parity-qwen-cot-real/summary.json) · [梯度稽核](../results/diamondhill-perf/rocm/parity-qwen-cot-real/trim-gradients.json)

`--cached-pack-reader` 使用 PyTorch 的變長 FlashAttention，把兩路 Reader 的投影與 FFN 各自縮到解答及 EOS 的查詢。每列 KV 到最後一個受監督位置為止，保留提示和此前的解答，Writer 仍使用整列。CUDA 可直接送入尾段查詢。ROCm 的變長實作從左上對齊因果遮罩，因此注意力入口先把查詢放回各列的絕對位置，再取回有效輸出。打包僅在訓練啟用，詞表損失沿用原有的監督位置與全域分母。[數值與吞吐](diamondhill-training-throughput.md#只計算受監督的-reader-查詢) · [重跑入口](../results/diamondhill-perf/rocm/parity-qwen-cot-real/reproduce.sh)

在單 GCD 將兩個 B8 微批合成一次 B16 時，可用 `--cached-loss-group-rows 8` 保留原本的詞表分塊、路由分位數和有效位置權重。實體批次需可被組大小整除。此配置可與 Reader 打包及 Writer 裁切合用。[同批量配對](diamondhill-training-throughput.md#writer-裁切與較大的實體微批)

`--cached-merge-vocab` 允許詞表投影跨過損失分組，路由分位數和組權重仍依 `--cached-loss-group-rows` 計算。`--cached-align-epoch-updates` 讓每輪結束於完整的全域更新，便於在快取列數與更新批量不整除時比較不同的微批和累積設定。開啟後會記錄在 checkpoint 的配置內。[詞表與 epoch 實測](diamondhill-training-throughput.md#合併詞表分塊與稀疏梯度)

稀疏詞表反向可透過實驗入口與 `--cached-merge-vocab` 合用，驗證仍沿用原版 CE 與 KL。配對重跑模式為 `pack-vocab-dense` 和 `pack-vocab-sparse`。[實驗入口](../results/diamondhill-perf/qwen_cot_sparse_vocab_probe.py) · [重跑腳本](../results/diamondhill-perf/rocm/parity-qwen-cot-real/reproduce.sh)

離線訓練可在 `--cached-pack-reader --fla-conv` 上加 `--cached-pack-writer`，讓 Writer 根據列偏移執行變長注意力、卷積及 DeltaNet 遞迴。`computed_input_tokens_since_start` 此時只計實際執行的 Writer 位置。此旗標只用於有打包資料的訓練微批。實測配方另用 `--cached-merge-vocab --chunk 4096`，96 列更新採 `--batch 48 --accumulate 2 --cached-align-epoch-updates`。[吞吐與數值驗證](diamondhill-training-throughput.md#writer-變長序列打包) · [重跑腳本](../results/diamondhill-perf/rocm/parity-qwen-cot-real/reproduce.sh)
