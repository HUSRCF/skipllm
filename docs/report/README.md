# SkipLLM 研究報告與結果索引

**12 月 19 日補充**　[0.8B 固定前綴對照與 9B 主模型選擇](dec19-comparisons.md) · [補測與重判入口](../../experiments/registered_v3/README.md)。0.8B Online 超越中段剪枝 Static18，仍落後連續前綴 HardTrunc18 達 3.11 個百分點。以下課程報告保留原封存口徑。

**State-Preserving Selective Layer Skipping for Hybrid Reasoning Models**

HKUST(GZ) DSAA 2012 Deep Learning，Fall 2026

SkipLLM 研究在自回歸生成期間，能否依每個 token 分配解碼深度，同時維持混合式語言模型的原生狀態及實際端到端速度。主要實驗保留 Qwen3.5 的 Gated DeltaNet 與全注意力，在淺路徑凍結可跳中段的狀態，在深路徑推進同一組狀態。

| 問題 | 已取得的證據 |
| --- | --- |
| 共享 KV 的優勢可以延伸到哪些任務？ | `web250m` 的生成等延遲點在 LAMBADA 與 ARC-Easy 有效。FineWeb 嚴格等層數下，動態模型的 BPB 高於固定 26 層。Qwen 事後換成無狀態 Reader 後，多步數學的能力明顯下降。 |
| 原生狀態凍結是否可訓練？ | Gather–Scatter 訓練與固定路由的逐步快取解碼通過 FP32 對照。統一判分的 6,101 道封存題中，0.8B 和 4B 線上組分別比同尺度等層靜態組高 6.33 和 11.05 個百分點。 |
| 這些增益能否落在實測延遲上？ | 4B-v4 在 162 道長推導題的獨占 4090 計時中，線上組平均 8.951 秒，Static24 平均 9.063 秒，Native32 平均 11.815 秒。0.8B-v3 的 48 題平均延遲則比 Static18 長。 |
| 深度分成四檔有何變化？ | 同權重、近等平均層數的 534 題比較中，四檔比二元多答對 26 題（+4.87 pp）。在 4,337 題公開競賽面板上，4B 四檔（25.73L）較 4B 二元高 +3.87 pp，9B 四檔（23.85L）以更低層數較 9B 二元（24.01L）高 +3.39 pp，並支持單權重五點無級調速（22.52L–32.00L）。 |
| 9B 跨領域是否可行？ | 二元與四檔四臂均已完成 9,033 道數學、程式碼與理科全集及 4090 獨占計時。4,337 題數學主面板上，二元線上（24.008L）勝 Static24 +7.91 pp，四檔線上（23.85L）進一步升至 28.41%（勝 Static24 +11.30 pp）；兩代四檔全深在 `GPQA 1024+限字母` 下與同配方 `Native32` 完全持平，在 2 輪 `9B-v2` 競賽數學上微超 `Native32 v2` +1.34 pp。 |

[封存 v3 重判分](evidence/v3-test-unified.json) · [4B-v4 長題計時](evidence/v4-math500-timing.json) · [四檔同卡補測](evidence/multigear-forced24-repeat.json) · [跨尺度四檔公開面板](evidence/multigear-public-supplement.json) · [9B 跨輪次配對](evidence/9b-v2-cross-epoch-paired.json) · [L13–20 分段預熱](evidence/9b-v2-branch-l13-20-seam.json) · [9B 進度快照](evidence/9b-progress-snapshot.json)

## 報告資料

| 文件 | 內容 |
| --- | --- |
| [NeurIPS Preprint 論文 PDF](paper/SkipLLM_Report_Siming_HUANG.pdf) | 正式四頁英文正文＋參考文獻＋四節附錄（LaTeX 源碼見 [main.tex](paper/main.tex)） |
| [16:9 簡報投影片 PPTX](slides/SkipLLM_Slides_Siming_HUANG.pptx) | 基於 HKUST(GZ) 官方母版的可編輯少字高圖版 15 頁主投影片＋參考文獻頁（含內嵌演講備註；配套 [PDF 預覽](slides/SkipLLM_Slides_Siming_HUANG.pdf)、生成腳本 [build_pptx.py](slides/build_pptx.py) 與 [plot_slide_diagrams.py](slides/plot_slide_diagrams.py)） |
| [口頭報告演講稿與雙語梗概](slides/speaker-script.md) | 逐頁中英雙語梗概、游標指引與 9 分鐘英文口播逐字稿 |
| [課程規格與四頁配置](course-report.md) | 截止時間、繳交規格、正文證據分配、影片與投影片順序 |
| [方法、資料與統計](methods-and-data.md) | 快取等價條件、路由目標、訓練資料系譜、去重、計分和比較方法 |
| [探索線與架構邊界](early-experiments.md) | 合成任務、Gemma、Qwen 事後改造與 `web250m` 原生預訓練 |
| [0.8B／4B 封存結果](native-skip-results.md) | NativeSkip、v3 八臂、4B-v4 公開面板、消融與速度 |
| [4B 四檔](multigear-results.md) | 配額與校準、固定深度階梯、同權重及獨立權重比較、尾延遲 |
| [9B 訓練與目前結果](qwen35-9b-progress.md) | 兩階段、Math／Science／Code、算子、checkpoint、各臂評測與進度 |
| [重現與核對](reproducibility.md) | 已封存輸入、入口、環境、產物路徑、統計限制與只讀檢查 |
| [9B DP4 工程紀錄](../qwen35-9b-dp4.md) | 逐段顯存、算子配對、4096 長序列與復原點 I/O |
| [文獻與資料來源](references.md) | 方法定位、模型與基準原始來源、報告引用指引 |
| [結果圖](figures/README.md) | 正文可用的向量圖與可重建腳本 |

## 可核對的結果

[證據清單](evidence/manifest.json) 為每份 JSON 保留原始實驗相對路徑、原檔 SHA256 與入庫副本 SHA256。原始與統一判分並列，計時檔保留各臂的聚合延遲及配對區間。逐題提示、解答全文和大體積權重使用既有 run store。 [重現與核對](reproducibility.md)

```bash
python3 docs/report/export-evidence.py --check
python3 docs/report/plot-results.py
```
