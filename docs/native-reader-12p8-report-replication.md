# 12.8 Mbit 閉卷報告複驗

每個種子使用一張包含 40,000 個實體的合成事實表，每個實體有 32 個 10-bit 屬性。標準報告包含六個閉卷欄位與兩個由提示提供的抄值欄位。報告微調保留 10% 的實體供評估，母權重預訓練涵蓋全表。整份全對要求欄位、格式與 EOS 全數正確。

## 種子 147

固定 26 層在撤鍵後把四分之一的報告樣本替換成純抄值報告，抄值由 256 提高到 510/512，整份報告全對由 13 提高到 70/256。動態 21↔36 層使用正向 CE 收益探針取得 122/256，逐題比較淨增 20.3 個百分點，95% 配對 bootstrap 區間為 12.5–28.5 個百分點。[逐題配對](../results/native-reader/capacity/d192-n40000-s147/report-diagnostics/directed-ce-vs-copy-mix26-paired-4090.json)

RTX 4090 的 48 題 eager batch 1 計時交錯跑兩遍，兩組每題都生成 33 tokens。動態路徑含線上探針的中位數為 356.0 ms，固定 26 層為 373.3 ms，加速 1.049×。動態跳率為 81.8%。[端到端計時](../results/native-reader/capacity/d192-n40000-s147/timing-keyed-graph/directed-ce-fixed26-copymix-4090.json)

在舊固定權重上，只把提示提供的正確值餵回自回歸生成，固定 26 層得到 55/256，固定 36 層得到 239/256。[提示值介入](../results/native-reader/capacity/d192-n40000-s147/report-diagnostics/copy-override-4090-heldout.json)

## 母權重格式稽核

三種閉卷格式各計 8,192 個值，純抄值計 2,048 個值並採自由生成。

| 種子與母權重 | 打包查詢 | 帶歷史值的查詢 | Statement | 純抄值 |
|---|---:|---:|---:|---:|
| 211，36 層 `split` e1040 | 7,805 | 7,800 | 7,330 | 2,046 |
| 283，26 層 `split` e1040 | 5,832 | 5,793 | 5,255 | 2,048 |
| 283，36 層 `split` e1040 | 7,911 | 7,836 | 10 | 2,048 |
| 283，36 層補訓後 e1052 | 8,051 | 8,023 | 10 | 2,048 |

283 的 36 層用峰值 `1e-4` 短續訓 12 輪曝光，把 statement 批次的占比從 20% 提高至 40%。e100 至 e1040 的 11 份原始 checkpoint 在 statement 都只有 3–13/8,192。[211 稽核](../results/native-reader/capacity/d192-n40000-s211/report-diagnostics/e1040-format-audit-4090.json) · [283 稽核](../results/native-reader/capacity/d192-n40000-s283/report-diagnostics/e1040-format-audit-4090.json) · [283 續訓稽核](../results/native-reader/capacity/d192-n40000-s283/report-diagnostics/e1052-format-audit-4090.json)

## 報告微調

211 使用原本每四步一次的事實重播，訓練初期先做純抄值暖身，之後持續混入四分之一純抄值報告。283 固定 26 層沿用 147 在撤鍵時開始混入的配方。以下命令在對應 e1040 母權重就緒後執行。

```bash
common=(--entities 40000 --fmt multicopy --start 1040 --steps 24000 --lr 3e-4
        --keyed --keyed-mix sample --keyed-ce-trigger 2.5 --keyed-decay-steps 4096
        --cuda-graphs)
python native_reader_capacity_dynamic.py fixed26 "${common[@]}" --seed 211 --copy-only-mix .25
python native_reader_capacity_dynamic.py dynamic "${common[@]}" --seed 211 --recipe36 split --copy-only-mix .25
python native_reader_capacity_dynamic.py fixed26 "${common[@]}" --seed 283 --copy-only-mix-on-key-decay .25
```

283 的短續訓可從原始 36 層 e1040 重跑。從 repo 根目錄執行 `PYTHONPATH=. python scripts/report_diagnostics/repair283.py`。格式評分與報告複評入口位於 `scripts/report_diagnostics/`。

## 24,000 步結果

單欄回憶與 statement 均使用 RTX 4090 複評。閉卷 CE 為訓練中的 keyed 欄位交叉熵，以 nats 計。

| 種子與配方 | 單欄回憶 / 8,192 | Statement / 8,192 | 終點閉卷 CE | 整份全對 / 256 |
|---|---:|---:|---:|---:|
| 211，固定 26 層 | 6,980 | 174 | 6.928 | 0 |
| 211，動態 21↔36 層，模板路由 | 7,888 | 81 | 6.928 | 0 |
| 283，固定 26 層 | 5,744 | 133 | 6.930 | 0 |

三組的母權重 statement 分別為 6,169、7,330 和 5,255/8,192，單欄回憶分別為 6,583、7,624 和 5,445/8,192。三組都停在撤鍵門檻 2.5 以上，因此 283 固定 26 層的純抄值混合尚未啟用。[211 固定 26 層](../results/native-reader/capacity/d192-n40000-s211/report-diagnostics/fixed26-long-copy-mix-4090.json) · [211 動態](../results/native-reader/capacity/d192-n40000-s211/report-diagnostics/dynamic-split-long-copy-mix-4090.json) · [283 固定 26 層](../results/native-reader/capacity/d192-n40000-s283/report-diagnostics/fixed26-copy-mix-4090.json)

這批原始母權重的報告微調中，283 的 36 層停在母權重稽核。後續混合續訓後的配對測試中，147 的動態組和固定 26 層分別得到 253/256 和 141/256，211 則分別得到 231/256 和 140/256。[147 配對測試](../results/native-reader/capacity/d192-n40000-s147/report-diagnostics/mixrep-final-heldout.json) · [211 配對測試](../results/native-reader/capacity/d192-n40000-s211/report-diagnostics/mixrep-final-heldout.json)

## 格式探針與延長續訓

在 211 原始固定 26 層母權重上，陳述格式 `k0` 答對 3,316/4,096。插入一組「屬性＋BLANK」後，`k1_blank` 的 **6/4,096** 含一個帶 BLANK 的欄位和七個未列欄位，沿用 512 個實體 × 8 欄的分母。帶 BLANK 的欄位為 0/512，所以只計七個未列欄位時是 **6/3,584**。標準報告 `k8_report` 則只計每份報告的六個閉卷欄位，分母為 3,072。[原始格式探針](../results/native-reader/capacity/n40000-ladder.json)

| 權重 | e1040 報告池 `k0` / 4,096 | 原 e1180 保留實體 `k0` / 4,096 | 原 e1180 保留實體 `k8_report` / 3,072 |
|---|---:|---:|---:|
| 147 固定 26 層 | 3,076 | 3,516 | 1 |
| 283 固定 26 層 | 2,749 | 3,270 | 3 |
| 283 固定 36 層 | 3 | 6 | 2 |

147 和 283 的固定 26 層在 e1140 之前就具備陳述取值能力，原 e1180 的標準報告仍接近猜測。延長續訓後，兩組的 e1280 保留實體 `k8_report` 分別達到 **2,615/3,072** 和 **2,313/3,072**。283 的固定 36 層則在原 e1180 的陳述和標準報告上都接近猜測。其延長組用來檢驗能否從兩種格式皆失效的起點恢復。[147 e1180](../results/native-reader/capacity/d192-n40000-s147/ffn1-split-fmt-multicopy-mixrep/static26/ladder-heldout.json) · [147 e1280](../results/native-reader/capacity/d192-n40000-s147/ffn1-split-fmt-multicopy-mixrep-restart-e1140-lr0.0003-stable100/static26/ladder-heldout.json) · [283 固定 26 層 e1180](../results/native-reader/capacity/d192-n40000-s283/ffn1-split-fmt-multicopy-mixrep/static26/ladder-heldout.json) · [283 固定 26 層 e1280](../results/native-reader/capacity/d192-n40000-s283/ffn1-split-fmt-multicopy-mixrep-restart-e1140-lr0.0003-stable100/static26/ladder-heldout.json) · [283 固定 36 層 e1180](../results/native-reader/capacity/d192-n40000-s283/ffn1-split-fmt-multicopy-mixrep/full36/ladder-heldout.json)

延長組從 e1140 權重重啟 AdamW，增加 100 輪穩定期曝光，並把退火從 e1140–e1180 推遲至 e1240–e1280。三項改動同時發生，恢復結果描述整套續訓配方，個別因素的貢獻未估計。事後續訓保留為診斷消融。[延長續訓入口](../native_reader_capacity_mixreport.py)

211 從頭混合組以 CPU BF16 複評同一批 512 個保留實體。固定 26 層的 e100、e150、e300 與固定 36 層的 e100、e150 上，`k8_report` 和 `k0` 的 CE 差距均小於 **0.05 nats**，兩種格式都隨訓練改善。同步改善的觀察限於種子 211 的這些早期里程碑。正式新種子採從初始化就混入標準報告的配方，後續算力優先用於從頭混合的種子與 25.6 Mbit 容量刻度。[211 早期探針](../results/native-reader/capacity/d192-n40000-s211/report-diagnostics/scratch-early-k0-k8-cpu.json) · [211 從頭訓練配方](../results/native-reader/capacity/mixreport-scratch-s211-launch.sh)
