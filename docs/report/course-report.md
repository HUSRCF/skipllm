# DSAA 2012 課程規格與報告配置

依 2026 Fall DSAA 2012 Deep Learning Project Guideline and Rubric 第 1–7 頁整理。正文建議沿用提案名稱 **State-Preserving Selective Layer Skipping for Hybrid Reasoning Models**，結果版本可由 [研究索引](README.md) 選取。

## 繳交規格

| 項目 | 配分 | 規格與截止 |
| --- | ---: | --- |
| Proposal | 5 | 一頁 NeurIPS PDF。課程文件列 10 月 16 日 23:59。 |
| Project report | 35 | NeurIPS preprint。正文含圖表最多 **四頁**，其後放參考文獻及附錄。12 月 11 日 **23:59**。 |
| Video presentation | 20 | 12 月 11 日 **23:59**。影片 MP4、8–10 分鐘，建議 16:9 與 1080p，最低 720p。投影片另外交 PDF，建議不超過 15 頁，參考文獻頁另計。 |

課程要求單一作者、與其他課程或學位計畫的取分工作切割，專題協助依課程規範辦理。此目錄整理可追溯的專題紀錄、圖表與寫作配置。正文、作者陳述、影片及課程上傳由報告作者核定。PDF 以課程公告的時間與提交欄位為準。 [NeurIPS 官方格式入口](https://neurips.cc/Conferences/2026/CallForPapers)

## 四頁正文分配

| 頁 | 內容與可以引用的實證 |
| --- | --- |
| 1 | Abstract、Introduction、Related Work。定義問題為在 stateful hybrid decoder 上維持逐 token 可變深度。三個可驗證命題為訓練與快取等價、接近靜態成本時的正確率差、四檔在同權重下的粒度效應。摘要先用完結的 0.8B／4B 結果。 |
| 2 | Method。以一張 L1–16／L17–28／L29–32 圖示狀態凍結。給 $a_t$、原始位置、Gather–Scatter 以及 Top-64 加尾桶的訓練式。交代資料、靜態/原生對照、sub-val 鎖閾及配對方法。 |
| 3 | Empirical Results。6,101 題兩尺度的 online、static、full、native 共同列，附上配對 CI。另給 4B-v4 的 4,337 題公開主檢定及 162 題硬體計時。每張表附樣本、cap 與設備。 |
| 4 | Analysis、Discussion、Conclusion。四檔 534 題同權重比較、0.8B 生成長度和平均延遲的反例、自然文本同層數 BPB 反例，配上一個詞元分流示例。9B 只選擇已核驗的跨領域面板與目前完成狀態。 |

文獻可用 [架構相關工作](references.md) 的五組對照。核心量化證據見 [封存 6,101 題](native-skip-results.md)、[四檔](multigear-results.md) 和 [先前探索線](early-experiments.md)。圖表可由 [向量圖](figures/README.md) 選取。

### 附錄與檢查

- 放入完整分割、token 和步數、prefill／decode／整題延遲分別定義、各 arm 的版本與門檻。
- 放入原始和統一判分差異、模板去重規則、公開完整集和非重疊子集的題數，交代共享題在聯合檢定只計一次。
- 以三個負結果支撐討論。嚴格等深的 FineWeb BPB、上層狀態被移除時的數學落差、四檔與獨立訓練二元各自的信賴區間。
- 將倫理與限制連到來源授權、生成的程式碼需隔離執行、資料重疊檢查範圍、不同硬體的 BF16 分岔與外推限制。
- 最後確認正文第四頁已包含重要分析，頁數不依賴評閱者翻閱附錄。引用資料應能回到 [證據清單](evidence/manifest.json)。

## 口頭報告順序

| 時段 | 投影片主題 | 畫面 |
| --- | --- | --- |
| 0:00–0:45 | 題目、目標、兩個完成結果 | 標題與一句可檢定問題 |
| 0:45–1:40 | 固定深度、共享 KV 與原生狀態 | 三種做法的快取圖 |
| 1:40–3:00 | 一次先驗路由、State freeze 與 Gather–Scatter | 用三個生成位置示意中段歷史 |
| 3:00–4:15 | 資料、KL 和公平比較 | 資料版本及固定閾值流程 |
| 4:15–5:45 | 0.8B／4B 封存主結果 | 同題配對區間圖 |
| 5:45–7:05 | 4B 公開競賽及真正的 ms／題 | 162 題的同卡對照 |
| 7:05–8:25 | 四檔與計算分流 | 同權重固定深度階梯與 tail latency |
| 8:25–9:15 | 何時生效、何時受限、9B 進度 | FineWeb 反例與跨領域讀數 |

每張投影片一個結論，圖表上標出樣本、單位和來源。末頁留限制與結語。課程文字建議錄製人像，評分主軸為 contribution、clarity、depth、literature review 與 formatting。
