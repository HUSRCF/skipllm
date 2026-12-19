# Qwen3.5-9B 兩階段訓練與跨領域進度

[12 月 19 日更新](dec19-comparisons.md)記錄 SciMCQ A 的 3,990 步終點、雙語 C 消融與 RTX 4090 分段計時。A 鐘形配額獲選作 9B 主模型，同流 Static24 和 Native32 的結果須另行驗收。

## 模型及資料

Qwen3.5-9B 具有 32 層、4096 隱藏維度，沿用 4B 的四層週期與 L1–16／L17–28／L29–32 路由切分。9B 有獨立輸出頭。接縫階段明確凍結 embedding、獨立 lm_head 及前段。線上跳層減少運算，所有 32 層的權重仍常駐。 [模型卡](https://huggingface.co/Qwen/Qwen3.5-9B) · [Stage 1 配置](evidence/9b-stage1-plan.json)

| 域 | 訓練題 | 通過軌跡 | 分割的回答 tokens |
| --- | ---: | ---: | ---: |
| Math | 89,562 | 156,805 | 26,181,512 |
| Science | 8,950 | 13,838 | 3,233,988 |
| Code | 26,857 | 26,857 | 7,537,073 |
| 合計 | **125,369** | **197,500** | **36,952,573** |

Code 占分割回答 tokens 約 20.4%。這是資料池統計。實際 Chat template tokenization 的回答加停止符欄位總計 36,826,933，整序列最長 3,939，context 4096，合規分割無長度丟棄。封存的 300 題 sub-val 有 33,123 個回答位置。 [分割](evidence/9b-data-split.json) · [Token 化及重播](evidence/9b-data-tokenized.json)

理科的 30K 母池回執收下 8,810 題，末輪對齊多來源後 8,950 題進最終分割。程式碼末次組裝新增 3,354 道且 1,607,686 個回答 token，final pool 累計 26,857 題。各輪核驗未通過、介面錯配、超時或截斷的比例各以該輪分母計算。裝置採樣包含本機 9B、兩台 Radeon 27B 和 Flash-Next 的回收分片，只有通過核驗才入庫。 [理科 30K 回執](evidence/9b-science-collection.json) · [最終程式碼收件](evidence/9b-code-collection.json)

## 訓練配方及結果

| 階段 | 兩個成對臂與 Native32 對照 | 主要數值 |
| --- | --- | --- |
| Stage 1，seam-only | 動態訓練 L29–32、norm、router。靜態訓練 L25–32、norm。凍結嵌入和獨立輸出頭。 | 1,600 步 × 40 列 × 1,024，兩臂各 **65,536,000** tokens。FineMath-4plus 和 FineWeb-Edu 各 32,768,000。 |
| Stage 2，full SFT | Dynamic 與 Static24 分別用 **第 1,600 步 Stage 1 終點**熱啟動。Native32 從原版模型起步，提供同配方單路徑 SFT 控制。 | 1,958 步，DP4，64 條監督樣本和 8 列重播／步。CE 損失的監督／重播權重 0.80／0.20。LR 1.5e-5 → 1.5e-6，150 步 warmup。 |

Stage 2 的每個已完成臂實際計數為 **25,448,404** 個多域回答監督位置及 **64,159,744** 個 4096-token 重播位置。混合重播池有 FineMath-4plus 和 FineWeb-Edu 各 1,932 訓練列，另 64 列 dev。這些計數與 Stage 1 的 65.536M 是各自的階段，重播位置數包括重用。Native32 的純 SFT 對照沒有配對 seam-only 初始化，解讀 native 與 dynamic-full 時保留此差異。 [Stage 2 計畫](evidence/9b-stage2-plan.json) · [Stage 1 Dynamic](evidence/9b-stage1-dynamic.json) · [Stage 1 Static24](evidence/9b-stage1-static.json)

| 完成的 Stage 2 臂 | sub-val Full CE | Inter CE | Short CE | 混合重播 4096 CE |
| --- | ---: | ---: | ---: | ---: |
| Dynamic，20↔32L | 0.163764 | 0.190587 | 0.305627 | 2.140976 |
| Static24 | 0.240709 | — | — | 2.711556 |
| Native32 | 0.156709 | — | — | 2.199174 |

動態交錯跨度回收率 81.092%，route KL Spearman 0.87992。封存門檻為 **2.46875**，sub-val 走深 29.84%，約 23.58L。這些是教師強制診斷，部署成本應用面板上的 free decoding 讀數。 [動態完訓](evidence/9b-stage2-dynamic.json) · [靜態完訓](evidence/9b-stage2-static24.json) · [Native32 完訓](evidence/9b-stage2-native32.json) · [門檻鎖](evidence/9b-threshold.json)

## 完成的程式碼與理科面板

下表是實際判分完成的兩個面板。Code cap 1024，Science cap 512。Stage 1 Static24 在本模板下所有這兩組輸出都觸及長度上限，判為截斷。這一列描述該階段和模板的組合。Code 的評分使用 HumanEval+／MBPP+ 測例，理科是 SciBench 數值與 GPQA-Diamond 的固定洗牌多選。

| 權重／模式 | HumanEval+／164 | MBPP+／378 | SciBench／580 | GPQA-Diamond／198 |
| --- | ---: | ---: | ---: | ---: |
| 原版 Native32 stock | 136（82.93%） | 270（71.43%） | 213（36.72%） | 42（21.21%） |
| Stage 1 Dynamic-full | 128（78.05%） | 266（70.37%） | 187（32.24%） | 40（20.20%） |
| Stage 1 Static24 | 0 | 0 | 0 | 0 |
| Stage 2 Static24 | 84（51.22%） | 199（52.65%） | 98（16.90%） | 39（19.70%） |
| Stage 2 Dynamic-online | **104（63.41%）** | **225（59.52%）** | **179（30.86%）** | **74（37.37%）** |
| Stage 2 Dynamic-full | 131（79.88%） | 261（69.05%） | 291（50.17%） | 83（41.92%） |
| Stage 2 Native32 | 132（80.49%） | 264（69.84%） | 312（53.79%） | 92（46.46%） |

Stage 2 online 在 EvalPlus 實際 24.210L、Science 24.330L。兩個面板均略超 Static24 的 24L，因此這些正確率差只在各自實際深度下解讀。Stage 2 Dynamic-full 在兩個程式面板與同資料流 Native32 僅差 1 題與 3 題，在 SciBench／GPQA 則因 Stage 1 通用重播預適應差異略低於直訓 Native32，但顯著高於原版 stock。

[Stock 與 Stage 1，EvalPlus](evidence/9b-baseline-evalplus.json) · [Stock 與 Stage 1，Science](evidence/9b-baseline-science.json) · [Stage 2 線上，EvalPlus](evidence/9b-dynamic-online-evalplus.json) · [Stage 2 線上，Science](evidence/9b-dynamic-online-science.json) · [Stage 2 Native32，EvalPlus](evidence/9b-native32-evalplus.json) · [Stage 2 Native32，Science](evidence/9b-native32-science.json) · [四臂規格](evidence/9b-evaluation-plan.json)

## 數學主面板與完整對標

下表為 cap 512 的已完成 Stage 2 評測。4,337 題聯合主面板由 1,624 道 Hendrycks MATH、2,673 道 OlympiadBench 開放文本題和 40 道 AMC 題組成。MATH-500 的 162 道非重疊題已包含在 1,624 題中。完整對標利用額外的 3,376 道補集。

| 面板 | Static24 | Dynamic-online | Dynamic-full | Native32 |
| --- | ---: | ---: | ---: | ---: |
| **聯合非重疊，4,337** | **742（17.11%）** | **1,085（25.02%）** | **1,816（41.87%）** | **1,766（40.72%）** |
| Hendrycks MATH 非重疊，1,624 | 376（23.15%） | 505（31.10%） | 848（52.22%） | 811（49.94%） |
| 其中無圖 Level 5，1,205 | 264（21.91%） | 372（30.87%） | 649（53.86%） | 603（50.04%） |
| OlympiadBench 開放文本，2,673 | 358（13.39%） | 567（21.21%） | 953（35.65%） | 936（35.02%） |
| AMC 2023，40 | 8 | 13 | 15 | 19（47.50%） |
| 完整 MATH-500，500 | 207（41.40%） | 281（56.20%） | 367（73.40%） | 360（72.00%） |
| 完整 Hendrycks MATH test，5,000 | 2,203（44.06%） | 2,762（55.24%） | 3,649（72.98%） | 3,620（72.40%） |

聯合主面板上，Dynamic-full 比 Native32 多答對 50 題，差 **+1.15 pp**（配對 95% CI **[−0.12, +2.35] pp**，407 勝／357 負，雙側 McNemar $p=0.0762$）。兩臂的 Stage 2 資料流相同，Stage 1 初始化與評測裝置分布有別。 [Native32 主面板](evidence/9b-native32-math-primary.json) · [配對明細](evidence/9b-math-native32-paired.json)

聯合主面板上，線上路由的實測解碼均深為 **24.008L**，Static24 為 24.000L。線上淨多答對 343 道，**+7.91 pp**，同題配對 95% CI **[+6.63, +9.18] pp**，586 勝／243 負，雙側 McNemar $p=1.79\times10^{-33}$。完整 MATH test 的線上組較 Static24 高 11.18 pp，標準全集提供描述性對標。全深組的聯合主集和補集分別有 2,889 與 2,248 道來自 MI250，解讀跨機準確率時保留裝置資訊。硬體等延遲關係將由獨占 4090 計時報告。 [三臂配對](evidence/9b-math-three-arm-paired.json) · [線上主集](evidence/9b-dynamic-online-math-primary.json) · [線上全集](evidence/9b-dynamic-online-math-canonical-extra.json)

針對 4,337 題主面板在 `cap=512` 截斷的樣本（Static24 1,285 題、Online 1,089 題、Full 1,026 題），以相同權重與鎖定門檻放寬至 **1,024 tokens** 重跑，並以同次生成回截 512（`matched_512`）剝離跨裝置 BF16 邊界擾動：Static24、Dynamic-online、Dynamic-full 在 513–1,024 區間新救回題數分別為 **+34 題（+0.78 pp）**、**+23 題（+0.53 pp）** 與 **+136 題（+3.14 pp）**，合併準確率達 **18.26%（792）**、**26.31%（1,141）** 與 **45.33%（1,966）**（仍截斷 529、413、378 題）。線上組對 Static24 的淨勝保持在 **+8.05 pp**（610 勝／261 負，配對 95% CI [+6.71, +9.38]，McNemar $p=5.97\times10^{-33}$）；而在 513–1,024 區間正常收尾的推導中，Full 的正確轉化率達 **23.9%**（136／570，較 4B-v4 Full 的 10.7% 翻倍），顯著高於二元 Online 的 **5.4%**（23／425，與 4B-v4 Online 的 5.2% 持平），印證超長鏈分差主要源於每步跨 12 層的累積狀態漂移而非 512 長度截斷。 [cap=1024 六臂回執](evidence/cap1024-followup.json) · [七臂跨尺度配對](evidence/cap1024-paired-seven-arms.json)

## 全集與當前運轉

每臂的公開註冊面板為 EvalPlus 542、Science 778、聯合非重疊數學主面板 4,337、Hendrycks MATH 完整集補集 3,376，合計 **9,033 道**。Native32-stock 和兩份 Stage 1 baseline 已有四面板彙整。正式 Stage 2 的即時分片數、已計分旗標、Native32 最新步及恢復點由 [9B 進度快照](evidence/9b-progress-snapshot.json) 記錄。正式的四臂速度點鎖定同一張獨占 4090、48 題、batch 1、每 8 題成塊輪換，與正確性 DP 分片分開。 [計時配置](evidence/9b-timing-plan.json)

截至 2026-12-10 的快照，Stage 2 四臂（Static24、Dynamic-online、Dynamic-full 與 1,958 步完訓的 Native32）均已完成全部 **9,033 道**註冊題目評測（EvalPlus、Science、4,337 題數學主面板與 3,376 題完整數學補集），DiamondHill 的 5,137 道 Dynamic-full 分片全部回收。獨占 RTX 4090 的 48 題四臂 `batch=1` 穿插計時已完結。Dynamic-online（均深 23.32L）純解碼為 **28.412 ms/token**（整題均值 3.824 秒、中位數 3.375 秒），Static24 純解碼為 **28.987 ms/token**（整題均值 3.752 秒、中位數 3.362 秒）。Dynamic-full 與 Native32 純解碼分別為 **37.589** 與 **37.834 ms/token**（整題均值 5.596 與 4.984 秒），線上組相對兩組 32L 全深基準的單詞元解碼加速分別為 **1.323×** 與 **1.332×**。 [運轉快照](evidence/9b-progress-snapshot.json) · [Native32 全集補集](evidence/9b-native32-math-canonical-extra.json) · [4090 四臂計時](evidence/9b-timing-4090-batch1.json)

四檔 `dyn20_24_28_32` 以最終 sub-val 報告鎖定三道門檻。正確性沿用上述 9,033 題與原判分器，逐詞元記錄實際深度。計時沿用 48 題與每 8 題輪換的配置，在同一張獨占 4090 上比對四檔線上、四檔全深、獨立二元線上、Static24 和 Native32。每次載入、轉回 CPU 與暖機均在計時區間外。 [執行方式](reproducibility.md#9b-四檔評測)

在同版 Dynamic BF16 權重與相同題幹上，4090／MI250 的八題全深抽查判分一致，三題文字不同，online 有一題判分差。因此線上評測使用原生 4090 分片，Dynamic-full 在 DiamondHill HIP 0–3 提交 2,889 道主面板加 2,248 道全集補集。自動回收核對問題 ID、checkpoint SHA、門檻與每片 hash，保留生成裝置。主機吞吐是排程資料。 [跨裝置抽查](evidence/9b-cross-device-parity.json) · [遠端分片配置](evidence/9b-offload-assignment.json)

## 9B 四檔漸進路由與兩輪消融

### 1-Epoch 四檔主評測與五點連續預算曲線（9B-v1 Four-Gear）

沿用同一份 1,958 步三域訓練配方與 1,600 步接縫預熱，將 9B 可跳中段拆為三個 4 層嵌套區塊（`dyn20_24_28_32`，出口 `20/24/28/32L`），於 `sub-val` 鎖定條件分位門檻 `[3.5625, 3.265625, 1.7265625]`（目標通過率 `48% / 30% / 12%`，開發集均深 `23.600L`，終點 `sub-val` 固定層 CE 為 `0.3279 / 0.2467 / 0.1812 / 0.1609`，交錯 CE `0.1835`）。全部 **9,033 道**公開題與獨占 RTX 4090 `batch=1` 計時均已完成：

| 面板 | 9B 二元 Online | **9B 四檔 Online** | 9B 四檔 Full（32L） | 9B Native32（v1） |
| --- | ---: | ---: | ---: | ---: |
| **競賽數學主面板，4,337** | 1,085（25.02%，24.01L） | **1,232（28.41%，23.85L）** | **1,837（42.36%）** | 1,766（40.72%） |
| 完整 Hendrycks MATH，5,000 | 2,762（55.24%） | **2,945（58.90%）** | **3,659（73.18%）** | 3,620（72.40%） |
| HumanEval+，164 | 104（63.41%） | **116（70.73%）** | 130（79.27%） | 132（80.49%） |
| MBPP+，378 | 225（59.52%） | **239（63.23%）** | 254（67.20%） | 264（69.84%） |
| SciBench，580 | 179（30.86%） | **222（38.28%）** | 300（51.72%） | 312（53.79%） |
| GPQA-Diamond，198 | 74（37.37%） | 70（35.35%） | 110（55.56%，MI250）／101（51.01%，4090） | 92（46.46%，4090） |

在 4,337 題競賽主面板上，四檔 Online 以更低的平均層數（`23.85L` vs `24.01L`）較二元 Online 淨增 **+147 題（+3.39 pp，配對 95% CI [+2.17, +4.66]，雙側 McNemar $p=1.44\times10^{-7}$）**。在單份四檔權重上僅調整門檻向量即可在 4,337 題與 48 題獨占 4090 計時面板掃出連續帕累托曲線（含同答對題 `Both-Correct` 加速比）：`22.52L → 20.15%`（`1.397×`）、鎖定點 `23.85L → 28.41%`（純解碼 `28.93 ms/tok`，`Both-Correct` 整題加速 `1.337×`）、`25.72L → 35.85%`（`1,555/4,337`，`1.233×`，正面超越滿血 4B-v4 Native32 的 `30.16%`）、`27.60L → 38.97%`（`1,690/4,337`，`1.184×`）、`32.00L → 42.36%`。 [四檔完訓](evidence/9b-multigear-complete.json) · [門檻鎖](evidence/9b-multigear-lock.json) · [4090 五臂計時](evidence/9b-multigear-timing.json) · [五點連續曲線與跨尺度補充](evidence/multigear-public-supplement.json) · [五點 Both-Correct 計時](evidence/9b-frontier-timings.json)

### 2-Epoch 全軌跡實驗、Native32 v2 對照與診斷消融（9B-v2）

為檢驗雙輪全軌跡覆蓋與帶監督接縫預熱的效果，`9B-v2` 預先封存共享排程（600 步帶題預熱＋3,916 步兩輪全參 SFT，完整覆蓋 `125,369` 道唯一題與 `197,500` 條驗真軌跡，擴充至 `20,000` 個不重複 `4,096`-token 重播窗，並啟用 `--seam-lr-scale 2.3333` 與 `--router-ema-momentum 0.99`；另預先去重封存 `1,193` 道 ScaleAI `GSM1k` 留待最終單次拆封，全程未觸碰）：

1. **全深零容量稅與單路對照**：同排程 `Native32 v2` 與 `Four-Gear v2` 均完成 3,916 步訓練與主面板評測。在 4,337 題競賽數學上，`Four-Gear v2 Full`（**41.11%，1,783/4,337**）顯著高於同排程 `Native32 v2`（**39.77%，1,725/4,337，+1.34 pp，$p=0.0363$**）；`EvalPlus` 為 `70.48%`（382/542）對 `68.63%`（372/542）；`SciBench` 為 `50.69%`（294/580）對 `51.03%`（296/580）。在 `GPQA-Diamond`（198 題，統一 RTX 4090 貪心生成）上，將上限放寬至 `1,024` tokens 並在模型自行寫出 `####` 後僅限制選取 `A–D` 字母時，**兩代四檔與單路 `Native32` 分數完全一致**：`v1` 同為 **110/198（55.56%）**，`v2` 同為 **98/198（49.49%，配對差 0.00 pp，95% CI [−7.58, +7.58]）**，證實四檔原始 `512` 自然分數回落源於零選擇題語料下的數值末行習慣與長度截斷，而非跳層容量損失。
2. **路由配額形狀與跨領域校準（P0 / P1）**：`9B-v2` 終點 `20L` 固定層 CE 降至 `0.2877`（`v1` 為 `0.3279`），`EvalPlus Online` 與 `SciBench Online` 升至 **67.90%（368/542）** 與 **41.90%（243/580）**。因全局 EMA 路由在純短數學 `sub-val` 鎖點 `[0.48, 0.30, 0.12]` 下於競賽集呈現兩極分流（`25.65L`，`32.49%`），而且原 SFT 語料僅含 `0.19%` 中文解答導致中文奧數淺層吃虧；零重訓改用鐘形配額 `[0.62, 0.36, 0.09]` 拉高 `24L/28L` 中間檔占比後，4,337 題追回 **+112 題至 35.07%（1,521/4,337，均深 26.32L，$p=1.13\times10^{-5}$）**。新建立的 `P1` 四域（英數、中數、程式碼、理科各 64 題無標籤等權）校準將各測試面板實測均深收斂至 **23.17–24.09L**。
3. **跨輪次整題增益與學習率／軌跡消融**：兩組 3,916 步 DP4 對照均已完成訓練與全集 `P1` 四域校準自回歸評測。跨輪次配對（`Step 1,958 → Step 3,916`，`Tail 1.0×`）確認第二輪訓練在所有主面板帶來統計顯著提升：`Online` 競賽數學 **+5.30 pp**（`18.56% → 23.86%`，$p=6.47\times10^{-16}$，其中中文數學 `+4.31 pp`）、`EvalPlus` **+5.54 pp**（`57.38% → 62.92%`，$p=0.0078$）、`Science` **+3.86 pp**（`26.22% → 30.08%`，$p=0.0216$）；`Full (32L)` 競賽數學亦由 `36.29%` 升至 **41.25%（1,789/4,337，+4.96 pp）**、理科升至 **48.33%（+4.37 pp）**。終點兩臂對比中，保留第二輪 `Top-2` 備選軌跡的 `Tail 1.0×` 在全深與交錯驗證損失（`32L CE 0.1668`、`Inter CE 0.1831`、`FineWeb CE 1.9852`）全面優於單軌重複的 `Short 2.33×`（`Inter CE 0.1957`），並在全深競賽數學多對 `+40` 題（`41.25%` vs `40.33%`，中文競賽子集 `+3.68 pp`，$p=0.0489$），但第二輪較長備選軌跡也使 `GPQA` `512`-token 截斷數由 `31` 增至 `48`。
4. **雙側分段接縫解凍（`L13–20`）、`DP8` 算子分攤調優與 `9B-P4` 主實驗封簽**：
   - **雙側接縫預熱與 `DP8` 加速**：將 600 步預熱拆為 `400 步純 Tail + 200 步開啟 L13–20 (0.25× LR)`，僅增加 `2.05` 分鐘耗時，即在 `sub-val` 上將 `20/24/28/32L` 與交錯 CE 同步壓低至 **0.4699 / 0.3093 / 0.1782 / 0.1319 / 0.2349**（較純 Tail 預熱改善 `-4.71%` 至 `-23.19%`，預熱末段交錯 KL 下降 `35.0%`，全參前百步均值改善 `19.7%`），並在全參第 800 步補齊了 `Tail 1.0×` 的 `20L/24L` 淺層短板。配套 `direct-dp8` 融合算子與重播微批分攤將單步耗時由 `14.36 s`（100 步融合對照 `12.31 s`）壓至 **10.58 s／步（`3,678.5 pos/s`，`+16.29%`，峰值顯存 `60.18 GiB`）**，配對 100 步曲線偏差 `< 0.24%`。
   - **`9B-P4` 純 Qwen 族系補盲排程**：在原 `125,369` 題池基礎上合入經零洩漏複驗的 **4,921 道**單一 Qwen 族系新題（`2,598` 道雙提示配平中文數學＋`2,323` 道原序／換序雙盲通過的緊湊英文理科選擇題；`GLM-5.3-Flash` 補採的 `385` 題僅作獨立金標排錯審查，標記 `76` 道潛在衝突題，保持 **0 條 GLM 軌跡入庫**）。最終封存 `130,290` 題、`202,421` 條軌跡、兩輪 **4,070 步**與 `18,680` 個零重複重播窗（`< 20,000` 窗上限），目前已完成首輪 `Step 2,035` 權重落盤並推進至第二輪後段。

[v2 完訓](evidence/9b-v2-done.json) · [Native32 v2 主面板](evidence/9b-v2-native32-primary.json) · [GPQA 1024+限字母診斷](evidence/9b-v2-gpqa-cap1024-letter.json) · [鐘形配額補測](evidence/9b-v2-bell-quota-paired.json) · [終點 P1 對決](evidence/9b-v2-epoch2-online-paired.json) · [跨輪次配對增益](evidence/9b-v2-cross-epoch-paired.json) · [L13–20 分段預熱](evidence/9b-v2-branch-l13-20-seam.json) · [P4 補丁封簽](evidence/9b-v2-p4-patch-manifest.json) · [P4 排程校驗](evidence/9b-v2-p4-schedule-check.json) · [GSM1k 封簽](evidence/9b-v2-gsm1k-seal.json)

## 系統與算子紀錄

- 9B 訓練使用 MI250 DP4、ZeRO-1 FP32 主權重與分塊卸載、FLA、4096 優化路徑。重要檢查有 decay／no-decay 參數組一致性、FP32 optimizer 狀態恢復、詞表頭的獨立權重、packed 卷積跨樣本隔離、對齊 64 的小微批和動態記憶體。
- 滾動完整恢復點保存模型、各 rank optimizer/RNG 及輸入進度；里程碑另存模型權重。啟動後採每 100 步 rolling、每 400 步 dev 驗證與主要權重封存。恢復 hash 應用當輪 checkpoint 配方，詳見 [重現說明](reproducibility.md)。
- DiamondHill 在一次 Native32 驗證後有 DRAM UECC 及 SIGBUS。故障時以已發布恢復點接回，12 個 4 KiB 頁在該次啟動讀到 HWPOISON。之後記憶體巡檢的同頁 deferred 回報會累加 EDAC 計數。機器異常與 GPU 訓練 throughput 各自登記。
- 單 4090 以相同最長 3,276-token 提示測 512 步 full-depth，同一副本的 batch 1／2／4 峰值 PyTorch reserved 分別為 17.29／17.82／18.99 GiB，解碼吞吐 26.2／51.0／104.2 tok/s。batch 2 的兩個輸出在這個樣本逐 token 一致，batch 4 有分岔。正式 online 仍用逐題路由和單題快取。 [批次顯存壓測](evidence/9b-batch-probe.json)

9B DP4 的 4,096 長題壓測覆蓋最長 4,037 個監督位置，峰值 reserved／allocated 為 60.73／60.25 GiB／GCD。成對詞表投影、RMSNorm、SwiGLU、CE 與 Top-64 KL 融合在正式入口反序配對中由 2,361.5 上升到 2,460.0 輸入位置／秒，兩次順序的幾何平均倍率 1.0382。這些是同工作量工程短測。持久盤寫入與校驗的配對及長塊逐算子計時可獨立核對。 [DP4 工程紀錄](../qwen35-9b-dp4.md) · [長題壓測](evidence/9b-mi250-long-sequence-gate.json) · [重播算子事件](evidence/9b-mi250-replay-events.json) · [復原點 I/O](evidence/9b-mi250-checkpoint-io.json)
