# 方法、資料與統計口徑

## 研究問題與對照

觀察是公式抄寫、標點與末行重述常伴隨較小的深淺分布差，首次求值和分支選擇則可能從中段深度獲益。SkipLLM 以原生混合主幹建立兩條可執行路徑，檢查相近成本下逐 token 的分配是否優於固定刪層。主要結論依同題配對取得。方法沿革及替代解釋見 [探索線](early-experiments.md) 和 [相關工作](references.md)。

| 臂 | 生成時執行 | 所回答的問題 |
| --- | --- | --- |
| Native | 與原模型同深的單路徑 SFT | 經相同資料與訓練日程後的全深基準 |
| Dynamic-full | 動態 checkpoint，強制每個位置全深 | 交織訓練是否改變全深能力 |
| Static | 保留早段和後段，固定切掉中段；同流 SFT | 相近平均運算量的固定深度基準 |
| Dynamic-online | 同一動態 checkpoint，依凍結的路由閾值選路 | 逐 token 分配的實際效果 |

0.8B 使用 `15↔24L` 與原生靜態 `L1–12 + L19–24`。4B、9B 使用 `20↔32L`，常駐 `L1–16 + L29–32`，中段 `L17–28` 可跳過，靜態基線為 `L1–16 + L25–32`。4B 四檔允許依序執行中段的零至三個完整四層週期。各實驗臂的起始權重和快取拓撲見 [模型實作](../../qwen_native_skip.py) 和 [四檔訓練實作](../../results/qwen35-4b-multiskip-v4-20261206/code/qwen_native_multiskip.py)。

## 快取與交織訓練

```mermaid
flowchart LR
  X["Token 與全域位置"] --> W["常駐 Writer L1–16"]
  W --> R["h16 路由"]
  R -->|深| M["中段 L17–28 推進 GDN 與 KV"]
  R -->|淺| F["沿用 h16，中段狀態凍結"]
  M --> T["常駐 Tail L29–32"]
  F --> T
  T --> Y["lm_head 與下一 token"]
```

Prefill 完整跑過該臂保留的所有層。生成時，writer 與 tail 在每個位置更新。走短路時，中段的 GDN 卷積窗、遞迴狀態及注意力 KV 原地保留。回到深路時，中段讀取此前走深的位置，RoPE 使用原序列位置，維持非連續位置的相對旋轉。原生模型最後一個 prefill 隱向量才投影到詞表。 [生成與快取入口](../../qwen_native_skip_eval.py) · [模型解碼](../../qwen_native_skip.py)

對一條訓練序列定義 $a_t\in\{0,1\}$，prompt 全部被選，回答位置按配額選出深路。Gather 取 $x_t$ 的有序子序列 $\{t:a_t=1\}$，保留各自原始位置。中段在每個樣本內運算，Scatter 將深路隱向量填回，短路位置仍採用 $h_{\mathrm{writer}}$。Tail 接收整條交織軌跡。樣本分界需要同時隔離注意力、因果卷積及 GDN 遞迴。沒有可驗證的 varlen 核時，用逐樣本或矩形路徑。 [FP32／BF16 等價性](evidence/v2-native-parity.json)

四檔對 $L17–20$、$L21–24$、$L25–28$ 分別使用嵌套集合 $M_3\subseteq M_2\subseteq M_1$。配額 $(q_1,q_2,q_3)$ 為各塊被執行的邊際比例，平均深度為 $20+4(q_1+q_2+q_3)$。$(0.48,0.30,0.12)$ 對應 23.6 層，和以 30% 概率全走 12 層中段的二元模型同預算。該恆等式描述層數及中段平均 KV 記錄數，實際延遲另量。 [條件門檻鎖](evidence/multigear-lock.json)

## 監督與選閾

對同一序列的純短路、純長路及交織路徑，計算回答位置的 CE。二元實驗常用

$$
L_{m math}=0.50,CE_{m inter}+0.35,CE_{m deep}
+0.15\left(0.5,CE_{m short}+0.5,KL(\mathrm{sg}[p_{\rm deep}]\Vert p_{\rm short})\right).
$$

KL 使用深路徑 top-64 詞元與其餘機率的尾桶，深路目標截斷梯度。全域分位點將 $\Delta=KL(\mathrm{sg}[p_{\rm deep}]\Vert p_{\rm short})$ 轉成路由標籤，距離分位點較遠的位置權重較高。這個 BCE 在典型配置另加 $0.05$。4B-v4 的 KL 對照及 9B 動態 Stage 2 在跳過位置另加 $0.20\,KL(\mathrm{sg}[p_{\rm deep}]\Vert p_{\rm inter})$。教師軌跡的最終答案核驗與學生在線路徑間的 KL 是兩個監督來源。 [損失實作](../../qwen_native_skip_sft.py) · [4B KL 同流消融](evidence/v4-kl-ablation.json) · [9B 實際設計](evidence/9b-stage2-dynamic-design.json)

選擇 checkpoint 及聯合路由頭使用開發資料。部署用固定閾值由 sub-val 的解碼位置分數鎖定。開發配額代表校準集的平均深度，實際生成的深度和長度隨題集及輸出分布改變。原本 v2 的 pilot 門檻選擇有探索性混雜，正式 v3 鎖閾以封存記錄為準。 [v3 原始終測封存](evidence/v3-test-original.json) · [v4 鎖定配方](evidence/v4-locked-recipe.json)

## 訓練資料系譜

| 快照 | 可用訓練題／保留軌跡 | 用於 |
| --- | ---: | --- |
| v2 核心採樣 | 18,124 道候選；16,086 道至少有一條通過 | 9B 緊湊提示，每題四抽、cap 384 |
| v2 SFT | 15,786／30,798，另 300 道 sub-val | 0.8B Reader 與原生線，4B 初期線 |
| registered-v3 | 62,964／114,270 | 0.8B 和 4B 同源訓練與 6,101 題封存終測 |
| 4B-v4 audited split | 86,636／151,407 | 4B 公開終測及同流四檔重訓，cap 448 驗收 |
| template-aware 重建數學池 | 89,562／156,805 | 9B 數學域。保留正式 4B-v4 的來源差異 |
| 9B 最終混合資料 | 125,369／197,500 | 合併上述數學池及驗證的 Science／Code，context 4096 |

registered-v3 保留 15,786 道 v2 SFT 題與 113 道救回題，合計 7,066 道 GSM8K、3,972 道 MATH、4,861 道開放式 MathQA。NuminaMath-1.5 主批 60,000 道候選留 39,192 道，備用批 12,000 道留 7,873 道。按最終題號與來源統計，共 62,964 道唯一題、114,270 條軌跡。 [v3 來源與摘要校驗](evidence/v3-training-sources.json)

後續版本加入 DeepScaleR、DAPO、Nemotron 等通過核驗的題幹和短軌跡。MathQA 正確選項轉為開放答案前核對參考公式和指定單位。樣本保留完整停止符，短軌跡以去重的等題權重輪換。驗收檢查包括截斷、控制標記、回溯詞、等價答案與選擇題殘留。9B 使用的多域比例和新增樣本詳見 [9B 資料清單](evidence/9b-data-split.json)。

9B 理科只接受具可判答案的題型，判分先核對單位，再採數值容差或符號等價。程式碼驗收要用正確的 callable 或標準 I/O 介面跑測例，保留通過的最短完整程式。訓練程式碼以來源題目和參考實作核驗，EvalPlus 另行隔離。 [理科蒐集](evidence/9b-science-collection.json) · [程式碼收件](evidence/9b-code-collection.json)

訓練題與 dev、pilot、test 依題號、正規化題幹及模板感知的文字重疊過濾。數學重建應使用已清除選項殘留的版本及 265 題隔離名單。對 FineMath／FineWeb 重播需在文檔級做重疊檢查，視窗級診斷另留。這些是專題後訓練資料的排重結果，基座語料可取得的資訊有限。 [v4 清洗記錄](evidence/v4-training-split.json) · [重建資料確認](evidence/rebuilt-math-split.json) · [重播查重](evidence/v3-replay-audit.json)

## 指標和跨面板比較

- 正確率按獨立題計數。開放答案用可核驗的數值、代數、集合等價，呈現原判分與同輸出統一重判。程式碼以 EvalPlus 通過加強測試的 greedy pass@1 統計。證明題可另報生成行為。
- 配對差 $\Delta=(n_{B\mathrm{only}}-n_{A\mathrm{only}})/N$。Bootstrap 以題為單位，同抽樣保留兩臂配對。McNemar 精確雙側檢定用不一致題。跨面板聯合檢定先移除重複題。小面板同時呈現 $k/N$。
- 自由生成的平均深度由實際走深次數計算。二元為 $L_s+(L_d-L_s)r$，且只用解碼位置估計 $r$。教師強制 FineWeb BPB 與自由生成延遲各自校準。
- 硬體計時在同一張獨占 RTX 4090 上以 `batch=1` 做同題交錯。分列 prefill、純解碼 ms/token、平均／P50／P90 ms／題和長度。Both-Correct 使用共同正確子集，另報分母。
- DP 以獨立分片提速，批次壓測與跨裝置吞吐都記錄裝置及精度。9B 的 Dynamic-full 部分公開數學分片由 MI250 生成，彙整時保留 shard provenance。四臂延遲需同卡計時。 [9B 裝置抽查](evidence/9b-cross-device-parity.json)
