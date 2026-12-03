# 從頭混合權重的電路定位報告

原生 36 層共享 KV 模型在同一種混合預訓練配方下，閉卷／抄值的線性可讀位置隨種子而異。211 在 Writer 內已有可用訊號，331 要經過第一個 Reader，379 則要經過第二個 Reader。211 使用 21↔36，331 使用 22↔36 作為各自的線上路由基準。

## 母權重的逐層探針

模型寬度為 192，前 18 層 Writer 產生共享 KV，短路徑保留末三層。任務使用 40,000 個實體，每個實體有 32 個 10-bit 屬性。每份報告包含六個閉卷欄位、兩個抄值欄位與格式 token。`hL` 是第 L 層之後的殘差，`z18` 是第 19 層注意力前的 RMSNorm 輸出，也是 21↔36 選擇器實際讀取的特徵。

每層用相同的 2,048 份報告池樣本擬合線性探針，只使用預測值 token 的位置。特徵標準化由擬合集決定，AUC 使用另外 256 份保留實體開發集報告及正確的生成前綴。母權重掃描第 12–33 層。保留實體有參與事實預訓練，但未出現在帶閉卷欄位的訓練報告中。

| 種子與母權重 | `h18` AUC | `h19` AUC | `h20` AUC | `hL` 首達 0.99 的層 | 路由候選 |
|---|---:|---:|---:|---:|---|
| 211 e1040 | 1.0000 | 1.0000 | 1.0000 | ≤12 | 21↔36，`z18` |
| 331 e1040 | 0.4771 | 1.0000 | 1.0000 | 19 | 22↔36，`h19` |
| 379 e1040 | 0.5179 | 0.5196 | 0.9988 | 20 | 診斷讀數 |
| 419 e0600，中途 | 0.99996 | 0.99994 | 0.99990 | ≤12 | 21↔36 候選，`z18` 0.99995 |
| 419 e1040 | 1.0000 | 1.0000 | 1.0000 | ≤12 | 21↔36，`z18` 1.0000 |

對 379，第 20 層的 AUC 已達 0.9988。即使短路徑比例達模板的 27/33，切在第 20 層的 23↔36 仍平均執行 25.36 層，相對固定 26 層的等層成本比為 1.025×。切在第 21 層時平均為 26.18 層。這些讀數定位了線性訊號首次清楚出現的區間。419 的 e0600 讀數來自穩定學習率階段，部署候選以退火後的 e1040 為準。[211 掃描](../results/native-reader/capacity/d192-n40000-s211/report-diagnostics/route-layer-scan-e1040.json) · [331 掃描](../results/native-reader/capacity/d192-n40000-s331/report-diagnostics/route-layer-scan-e1040.json) · [379 掃描](../results/native-reader/capacity/d192-n40000-s379/report-diagnostics/route-layer-scan-e1040.json) · [419 e0600 掃描](../results/native-reader/capacity/d192-n40000-s419/report-diagnostics/route-layer-scan-e0600.json)

331 和 379 的線性 AUC 分別在 L18→L19、L19→L20 單層躍升。211 與 419 e0600 在掃描起點 L12 就已可讀，L18 是 Writer 完成共享 KV 並開始允許跳層的切點。

419 在 e1040 的固定 26／36 層母權重，保留實體陳述探針分別為 3,039／3,413（各 4,096 個值），`k8_report` 分別為 2,264／2,673（各 3,072 個閉卷值）。兩種深度都通過陳述格式稽核。退火後的 `h18` 和 `z18` AUC 都為 1.000。[419 固定 26 格式](../results/native-reader/capacity/d192-n40000-s419/ffn1-split-fmt-mixrep/static26/ladder-heldout.json) · [419 固定 36 格式](../results/native-reader/capacity/d192-n40000-s419/ffn1-split-fmt-mixrep/full36/ladder-heldout.json) · [419 e1040 掃描](../results/native-reader/capacity/d192-n40000-s419/report-diagnostics/route-layer-scan-e1040.json)

## 331 的 22↔36 部署基準

從 331 的 `full36 e1040` 以峰值學習率 `1e-4` 做 12,000 步模板路由微調。短路徑執行第 1–19、34–36 層，`reader_prefix=1`。未經路徑適配的母權重在這條短路徑下抄值為 0/512，適配後為 **508/512**，閉卷為 **1,421/1,536**。微調後的 `h19` 線性 AUC 維持 1.000。結果支持 22 層路徑可以適配，微調同時更新了多層權重，個別層的貢獻未分離。[微調設定](../results/native-reader/capacity/d192-n40000-s331/report-dynamic-fmt-mixrep/dynamic-from-e1040-lr0.0001-s12000-srcsplit-reader-prefix1-graph/design.json) · [微調前後](../results/native-reader/capacity/d192-n40000-s331/report-dynamic-fmt-mixrep/dynamic-from-e1040-lr0.0001-s12000-srcsplit-reader-prefix1-graph/done.json)

部署基準使用 `step-12000.safetensors` 和 `selector-ce-gain/probe.safetensors`。12,417 參數的有向 CE 選擇器讀取凍結的 `h19`，分數 ≤`6.674142360687256` 時走短路徑。開發集上，模板和線上選擇器答對同一批 **171/256**，短路徑比例為 81.83%，平均執行 24.54 層。相較同學習率的 21↔36 模板微調，171 對 151 的配對差為 **+7.8 個百分點**（95% CI 2.3–13.3）。相較多跑 4,000 步的 0% 誤路由對照，171 對 157 的配對差為 **+5.5 個百分點**（95% CI 0.0–10.9）。[選擇器校準](../results/native-reader/capacity/d192-n40000-s331/report-dynamic-fmt-mixrep/dynamic-from-e1040-lr0.0001-s12000-srcsplit-reader-prefix1-graph/selector-ce-gain/report.json) · [路徑配對](../results/native-reader/capacity/d192-n40000-s331/report-dynamic-fmt-mixrep/dynamic-from-e1040-lr0.0001-s12000-srcsplit-reader-prefix1-graph/h19-linear-dev.json) · [線上逐題比對](../results/native-reader/capacity/d192-n40000-s331/report-dynamic-fmt-mixrep/dynamic-from-e1040-lr0.0001-s12000-srcsplit-reader-prefix1-graph/online-vs-template-dev.json)

## 211 的線上結果與全深度差距

在 211 從頭混合組的 256 份保留實體測試報告上，固定 26 層答對 **35** 份，21↔36 線上選擇器答對 **91** 份，固定 36 層答對 **116** 份。固定 36 層由開發集選出 e1040 母權重。相較固定 26 層，動態組多 **21.9 個百分點**（95% CI 14.5–28.9）。相較固定 36 層，仍低 **9.8 個百分點**（95% CI −14.8 至 −4.7），多對 12 份、少對 37 份。

| 211 報告路徑 | 閉卷欄位 /1,536 | 抄值欄位 /512 | 六欄閉卷皆對 /256 | 整份全對 /256 |
|---|---:|---:|---:|---:|
| 固定 36 層 e1040 | 1,231 | 511 | 117 | 116 |
| `3e-5` 動態模板 | 1,188 | 482 | 102 | 91 |
| `3e-5` 動態線上 | 1,194 | 482 | 102 | 91 |

線上組相對固定 36 層的單欄閉卷正確率低 2.4 個百分點，抄值低 5.7 個百分點。25 份整份差距中，15 份來自六欄閉卷皆對的淨差，剩餘 10 份是六個閉卷欄位全對後，因抄值、格式或 EOS 未達整份全對的淨差。這是自由生成的計分拆解，自回歸前綴仍能讓不同欄位的錯誤互相影響。欄位獨立近似會把固定 36 層的六欄皆對率估成 26.5%，實測為 45.7%。同一份動態權重在模板路由下也落後 25 份，因此這個總分差距在改用線上選擇器前就已存在。[211 逐題測試](../results/native-reader/capacity/d192-n40000-s211/report-diagnostics/mixrep-scratch-final-heldout.json) · [211 模板對照](../results/native-reader/capacity/d192-n40000-s211/report-dynamic-fmt-mixrep/dynamic-from-e1040-lr3e-05-s12000-srcsplit-graph/done.json)

正式動態組以峰值 `3e-5` 微調 12,000 步。`3e-4` 消融的模板抄值增至 502/512，閉卷降至 1,103/1,536，整份全對降至 82/256。同一單欄 DRILL 測試中，母權重、`3e-5` 和 `3e-4` 動態權重的全深度回收量分別為 10.58、10.65、10.72 Mbit。這個步長對照的閉卷掉點出現在報告生成，單欄取值保留。[母權重 DRILL](../results/native-reader/capacity/d192-n40000-s211/ffn1-split-fmt-mixrep/full36/done-e1040.json) · [正式微調設定](../results/native-reader/capacity/d192-n40000-s211/report-dynamic-fmt-mixrep/dynamic-from-e1040-lr3e-05-s12000-srcsplit-graph/design.json) · [3e-4 消融](../results/native-reader/capacity/d192-n40000-s211/report-dynamic-fmt-mixrep/dynamic-from-e1040-lr0.0003-s12000-srcsplit-graph/done.json)

## 419 的低學習率對照

419 的 `3e-5` 動態組微調 12,000 步後，`h18` 和 `z18` 的保留實體線性 AUC 仍是 1.000。測試集上，模板抄值 **323/512**、閉卷 **881/1,536**、整份全對 **1/256**。線上選擇器整份全對 **0/256**，首錯有 187 份出現在走短路徑的格式位置。固定 26 層和固定 36 層分別答對 **63** 和 **184** 份。這組權重已有可讀的 L18 訊號，短路徑在相同低學習率下仍無法可靠生成報告。全深度單欄 DRILL 回收量從母權重 12.04 Mbit 到微調後的 12.15 Mbit。[微調後探針](../results/native-reader/capacity/d192-n40000-s419/report-diagnostics/route-layer-scan-dynamic-lr3e-5-s12000.json) · [模板與 DRILL](../results/native-reader/capacity/d192-n40000-s419/report-dynamic-fmt-mixrep/dynamic-from-e1040-lr3e-05-s12000-srcsplit-graph/done.json) · [419 逐題測試](../results/native-reader/capacity/d192-n40000-s419/report-diagnostics/mixrep-scratch-final-heldout.json)

用相同的 e1040 母權重與 12,000 步配方，在本機 4090 GPU 3 補跑峰值 `1e-4`。保留實體開發集上，模板全對由 **1/256** 升到 **161/256**，抄值由 **321/512** 升到 **509/512**，閉卷由 **910/1,536** 升到 **1,367/1,536**。有向 CE 選擇器在相同 **81.82%** 跳率的 `template_rate` 操作點，線上全對同樣由 **1/256** 升到 **161/256**，新版線上的閉卷與抄值為 **1,368/1,536** 和 **509/512**。用最低短路徑比例 78% 的既有規則掃門檻，`1e-4` 組選到 `template_rate`。本次補跑限開發集。[兩組開發集對照](../results/native-reader/capacity/d192-n40000-s419/report-diagnostics/step-size-dynamic-dev.json) · [門檻掃描](../results/native-reader/capacity/d192-n40000-s419/report-dynamic-fmt-mixrep/dynamic-from-e1040-lr0.0001-s12000-srcsplit-graph/selector-ce-gain/report.json)

## 379 的 23↔36 邊界驗證

379 從 e1040 母權重以 `1e-4` 微調 12,000 步，短路徑執行第 1–20、34–36 層。12,417 參數的有向 CE 選擇器讀取 `h20`，在保留實體開發集的閉卷／抄值 AUC 為 **0.99924**。閾值在開發集鎖定。測試集的短路徑比例為 81.85%，線上全對 **155/256**，抄值 **506/512**，閉卷 **1,402/1,536**。模板為 158/256。固定 26 層為 42/256，固定 36 層為 193/256。線上組相對固定 26 層提升 **44.1 個百分點**（95% CI 36.7–51.6），相對固定 36 層低 **14.8 個百分點**（95% CI −20.7 至 −9.0）。[選擇器校準](../results/native-reader/capacity/d192-n40000-s379/report-dynamic-fmt-mixrep/dynamic-from-e1040-lr0.0001-s12000-srcsplit-reader-prefix2-graph/selector-ce-gain/report.json) · [配對測試](../results/native-reader/capacity/d192-n40000-s379/report-diagnostics/mixrep-scratch-prefix2-final-heldout.json)

兩種路徑在 4090 的 32 題交錯計時中均生成 33 tokens。動態組端到端中位數 **369.47 ms**，固定 26 層 **369.61 ms**，中位數比值 **1.0004×**（按題配對 bootstrap 95% CI 0.9974–1.0030）。在這個速度下，379 提高了整份準確率，即時加速估計接近零。[379 窄模型計時](../results/native-reader/capacity/d192-n40000-s379/report-dynamic-fmt-mixrep/dynamic-from-e1040-lr0.0001-s12000-srcsplit-reader-prefix2-graph/timing-test-b1-4090.json)

## RTX 4090 延遲

每項計時對相同的 32 題交錯跑兩輪。窄模型使用 eager batch 1 自由生成並計入線上選擇器。寬模型使用隨機 BF16 權重，回放各自窄模型記錄的提示、輸出 token 和逐 token 路由。寬模型的數字只用於尺度對照，計時中省去線上選擇器。

| 種子與路徑 | 寬度 | 固定 26 層中位數 | 動態或回放中位數 | 相對固定 26 層 | 相對固定 36 層 |
|---|---:|---:|---:|---:|---:|
| 211，21↔36 | 192 | 376.0 ms | 359.4 ms | 1.046× | 1.337× |
| 211，21↔36 | 4,096 | 451.1 ms | 418.7 ms | 1.077× | 1.435× |
| 211，21↔36 | 5,120 | 623.6 ms | 573.3 ms | 1.088× | 1.482× |
| 331，22↔36 | 192 | 373.9 ms | 364.7 ms | 1.025× | 1.311× |
| 331，22↔36 | 4,096 | 468.3 ms | 446.7 ms | 1.048× | 1.383× |
| 331，22↔36 | 5,120 | 623.5 ms | 590.7 ms | 1.055× | 1.438× |
| 379，23↔36 | 192 | 369.6 ms | 369.5 ms | 1.0004× | 1.277× |
| 379，23↔36 | 4,096 | 442.1 ms | 434.0 ms | 1.019× | 1.363× |
| 379，23↔36 | 5,120 | 622.1 ms | 607.7 ms | 1.024× | 1.395× |

331 的固定 26 層有格式取值失敗，其數字用於延遲參照。現有逐題測試和同權重計時同時勝過固定 26 層的案例包括事後混合續訓的 147、211，以及從頭混合的 211。兩個 211 案例共用種子，代表兩種訓練流程。[147 逐題測試](../results/native-reader/capacity/d192-n40000-s147/report-diagnostics/mixrep-final-heldout.json) · [147 計時](../results/native-reader/capacity/d192-n40000-s147/report-diagnostics/mixrep-picked-timing-b1-4090.json) · [211 事後續訓逐題測試](../results/native-reader/capacity/d192-n40000-s211/report-diagnostics/mixrep-final-heldout.json) · [211 事後續訓計時](../results/native-reader/capacity/d192-n40000-s211/report-diagnostics/mixrep-picked-timing-b1-4090.json)

計時原始記錄包含每題、每輪的延遲。[211 窄模型](../results/native-reader/capacity/d192-n40000-s211/report-diagnostics/mixrep-scratch-timing-b1-4090.json) · [211 寬 4,096](../results/native-reader/capacity/d192-n40000-s211/report-diagnostics/mixrep-scratch-wide-w4096-4090.json) · [211 寬 5,120](../results/native-reader/capacity/d192-n40000-s211/report-diagnostics/mixrep-scratch-wide-w5120-4090.json) · [331 窄模型](../results/native-reader/capacity/d192-n40000-s331/report-dynamic-fmt-mixrep/dynamic-from-e1040-lr0.0001-s12000-srcsplit-reader-prefix1-graph/timing-dev-b1-4090.json) · [331 寬 4,096](../results/native-reader/capacity/d192-n40000-s331/report-dynamic-fmt-mixrep/dynamic-from-e1040-lr0.0001-s12000-srcsplit-reader-prefix1-graph/wide-replay-dev-w4096-4090.json) · [331 寬 5,120](../results/native-reader/capacity/d192-n40000-s331/report-dynamic-fmt-mixrep/dynamic-from-e1040-lr0.0001-s12000-srcsplit-reader-prefix1-graph/wide-replay-dev-w5120-4090.json)

379 的 4,096 與 5,120 寬度回放使用同一批 23↔36 路由軌跡。[379 寬 4,096](../results/native-reader/capacity/d192-n40000-s379/report-dynamic-fmt-mixrep/dynamic-from-e1040-lr0.0001-s12000-srcsplit-reader-prefix2-graph/wide-replay-test-w4096-4090.json) · [379 寬 5,120](../results/native-reader/capacity/d192-n40000-s379/report-dynamic-fmt-mixrep/dynamic-from-e1040-lr0.0001-s12000-srcsplit-reader-prefix2-graph/wide-replay-test-w5120-4090.json)

## 保留實體測試主表

準確率使用各種子 256 份保留實體測試報告，固定路徑權重與線上閾值由開發集鎖定。差距為相對固定 26 層的逐題配對差與 95% bootstrap 區間。速度比來自同一權重在 4090 的 eager batch 1 端到端中位數。

| 訓練方式 | 種子 | 路徑 | 固定 26 層 | 動態線上 | 固定 36 層 | 差距與 95% CI | 4090 速度比 |
|---|---:|---|---:|---:|---:|---:|---:|
| 事後混合 | 147 | 21↔36 | 141 | 253 | 255 | +43.8 [37.5, 50.0] pp | 1.042× |
| 事後混合 | 211 | 21↔36 | 140 | 231 | 236 | +35.5 [28.9, 42.2] pp | 1.047× |
| 從頭混合 | 211 | 21↔36 | 35 | 91 | 116 | +21.9 [14.5, 28.9] pp | 1.046× |
| 從頭混合 | 379 | 23↔36 | 42 | 155 | 193 | +44.1 [36.7, 51.6] pp | 1.0004× |
| 從頭混合 | 419 | 21↔36 | 63 | 0 | 184 | −24.6 [−30.1, −19.5] pp | 1.054× |

事後混合在 147、211 的完整報告比固定 36 層分別少 2、5 份，兩組配對區間都含零。從頭混合的 211 和 379 在測試中仍分別落後固定 36 層 25、38 份。419 的速度比來自線上組 349.74 ms、固定 26 層 368.61 ms 的中位數。這一列在準確率驗收失敗。[419 4090 計時](../results/native-reader/capacity/d192-n40000-s419/report-diagnostics/mixrep-scratch-timing-b1-4090.json)

## 25.6 Mbit 容量刻度

在 80,000 個實體的單欄查詢任務上，兩種深度各完成 640 輪曝光和 1,024,000 次更新，最後 40 輪退火。表中的回收量由保留測試查詢的值交叉熵估算。兩個種子的 36 層模型在 e340 均已超過同種子固定 26 層的 e640 讀數。從 e340 到 e640 兩種深度都繼續回收資訊，差距描述這段訓練預算下的記憶表現。

| 種子 | 固定 26 層 e640 | 固定 36 層 e640 | 36 層多回收 |
|---|---:|---:|---:|
| 147 | 9.74 Mbit | 15.87 Mbit | 6.14 Mbit |
| 211 | 11.02 Mbit | 15.63 Mbit | 4.61 Mbit |

差值按原始讀數計算。[147 固定 26](../results/native-reader/capacity/d192-n80000-s147/ffn1-split-wsdfork600/static26/done-e640.json) · [147 固定 36](../results/native-reader/capacity/d192-n80000-s147/ffn1-split-wsdfork600/full36/done-e640.json) · [211 固定 26](../results/native-reader/capacity/d192-n80000-s211/ffn1-split-wsdfork600/static26/done-e640.json) · [211 固定 36](../results/native-reader/capacity/d192-n80000-s211/ffn1-split-wsdfork600/full36/done-e640.json)

## 路由適配協議

1. 使用退火後的 `full36` 母權重。從第 12–24 層掃描開發集線性 AUC，另取實際路由特徵 `z18`。要定位更深的訊號時用 `--last-layer 33`。
2. 以開發集 AUC ≥0.99 作為候選門檻。在目前驗過的第 18、19 層中選擇最早合格的位置，並要求模板跳率下的平均層數低於 26。輸出的 `candidate` 包含對應 `reader_prefix` 和預期深度。沒有合格位置時，輸出 `null`。0.99 是本報告採用的篩選值。
3. 從母權重按該切點做模板微調，確認格式、抄值和閉卷。凍結主幹後訓練有向 CE 選擇器，在開發集鎖定閾值，檢查短路徑比例、整份全對和逐題錯路由。通過後，用配對測試與 4090 eager batch 1 計時判定部署收益。線性 AUC 衡量指定欄位在正確前綴下是否可讀，部署判定以自由生成為準。

在專案根目錄執行以下命令可重現 379 的診斷。移除 `--last-layer 33` 即使用新種子的預設掃描範圍。[掃描程式](../native_reader_capacity_route_scan.py)

```bash
base=results/native-reader/capacity/d192-n40000-s379
python native_reader_capacity_route_scan.py \
  "$base/ffn1-split-fmt-mixrep/full36/e1040.safetensors" \
  --seed 379 --last-layer 33 --out "$base/report-diagnostics/route-layer-scan-e1040-recheck.json"
```

## 379 的第 18 層輔助損失對照

短路徑的尾三層也可讀取共享 KV。331 的 21↔36 微調在開發集達到 503/512 抄值時，`h18` 的線性 AUC 仍為 0.473。兩個 379 從頭對照因此直接從 `h18` 計算輔助損失。兩組沿用原始 379 的初始化、資料順序、AdamW、更新次數與 e1000–e1040 退火，每個批次都保留原本的 36 層主損失。[331 層級診斷](../results/native-reader/capacity/d192-n40000-s331/report-diagnostics/task-feature-geometry/diagnostics.json)

| 對照 | 輔助損失 | 權重 | 每輪作用範圍 |
|---|---|---:|---|
| A | `h18` 經共用 final RMSNorm 和詞表投影的 CE | 0.25 | 80 批純抄值報告的八個值位置，拆批後 160 次更新 |
| B | `h18` 的 192→1 線性欄位分類 BCE | 0.10 | 100 批混合報告的八個值位置，拆批後 200 次更新 |

A 使用原始詞彙目標。B 使用閉卷／抄值標籤，輔助頭存於續訓狀態。兩個損失對共享 KV 投影與第 19–36 層的直接梯度均為零。每組在 e200、e400、e600、e1040 掃描 `h18` 和 `z18`，測保留實體 `k0`／`k8_report`，並與同曝光原始 379 的單欄 DRILL 回收量配對。回收量低於對照 2% 會標記在里程碑結果中。e1040 的兩個 AUC 都達 0.99、DRILL 回收量在對照 2% 以內，且 `k0` CE 低於均勻猜測時，分別以 `3e-5` 和 `1e-4` 做 21↔36 微調，接有向 CE 選擇器與同題 4090 計時。[訓練入口](../native_reader_capacity_mixreport.py) · [里程碑評估與下游入口](../results/native-reader/capacity/mixreport-s379-writer-aux-checkpoints.sh)

| e200 配方 | `h18` AUC | `z18` AUC | `k0` /4,096 | `k8_report` /3,072 | DRILL 回收量 |
|---|---:|---:|---:|---:|---:|
| 原始 379 | 0.5105 | 0.5146 | 499 | 391 | 4.285 Mbit |
| A，純抄值 CE `0.25` | 1.0000 | 1.0000 | 390 | 284 | 3.118 Mbit（−27.2%） |
| B，欄位 BCE `0.10` | 1.0000 | 1.0000 | 728 | 562 | 5.242 Mbit（+22.3%） |

兩種輔助目標都讓保留實體的欄位訊號在第 18 層線性可讀。A 在 e200 的單欄回收量超過 2% 的容忍差，當時加跑了 `0.10` 同初始化對照。這些同曝光數字反映學習進度。[A e200](../results/native-reader/capacity/d192-n40000-s379/ffn1-split-fmt-mixrep-h18-copy-exit0.25/full36/anchor-check-e0200.json) · [B e200](../results/native-reader/capacity/d192-n40000-s379/ffn1-split-fmt-mixrep-h18-role0.1/full36/anchor-check-e0200.json)

### 封檔附表

兩組在 e1040 的 `h18` 與 `z18` AUC 均為 1.000。開發集用於選擇 `21↔36` 微調學習率和路由門檻，選定後各評一次保留實體測試集。固定 36 層欄使用各分支自己的 e1040 母權重，固定 26 層欄使用同一份已選定的對照權重。速度比來自乾淨 4090 上 32 道開發集題目各兩次的 eager batch 1 交錯中位數。 [開發集鎖定](../results/native-reader/capacity/closure-419-379/379-dev-selection.json) · [A e1040](../results/native-reader/capacity/d192-n40000-s379/ffn1-split-fmt-mixrep-h18-copy-exit0.25/full36/anchor-check-e1040.json) · [B e1040](../results/native-reader/capacity/d192-n40000-s379/ffn1-split-fmt-mixrep-h18-role0.1/full36/anchor-check-e1040.json)

| 379 分支 | DRILL 回收量相對原始組 | dev 選定 LR | 固定 26 層 /256 | 母權重固定 36 層 /256 | 線上 `21↔36` /256 | 對 26 層淨增與 95% CI | 對 26 層速度比 |
|---|---:|---:|---:|---:|---:|---:|---:|
| A，純抄值 CE `0.25` | −1.47% | `1e-4` | 42 | 130 | 143 | +39.5 [31.6, 46.9] pp | 1.047× |
| B，欄位 BCE `0.10` | −0.73% | `3e-5` | 42 | 168 | 183 | +55.1 [47.7, 62.1] pp | 1.048× |

兩分支在固定 36 層母權重時已相差 38 份報告，線上相差 40 份。各自微調後比自己的母權重多 13、15 份。母權重與選定學習率都隨分支改變，因此這些差值用於描述比較。 [A 測試](../results/native-reader/capacity/closure-419-379/379-copy-exit0.25-final-heldout.json) · [A 計時](../results/native-reader/capacity/closure-419-379/379-copy-exit0.25-timing-b1-4090.json) · [B 測試](../results/native-reader/capacity/closure-419-379/379-role0.1-final-heldout.json) · [B 計時](../results/native-reader/capacity/closure-419-379/379-role0.1-timing-b1-4090.json)

419 的對稱補測止於開發集。固定 26 層、固定 36 層分別以 `3e-5` 達到 56/256、197/256，`21↔36` 以 `1e-4` 達到 161/256。211 從頭組既有線上測試採用 `3e-5`，為 91/256，固定 36 層為 116/256。d=192 實驗於此封檔。 [419 對稱補測與 211 核對](../results/native-reader/capacity/closure-419-379/419-symmetric-dev.json)
