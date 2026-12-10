# 報告圖表

圖表的結果來自已入庫的聚合 JSON。PDF 為可嵌入 LaTeX 的向量圖，PNG 可在 GitHub 或投影片載入。

## 封存及公開未見的配對區間

![四組線上相對靜態準確率差與配對信賴區間](paired-accuracy.png)

兩個 6,101 題點使用統一判分。4B-v4 與 9B Stage 2 使用同一套 4,337 道聯合去重公開題。CI 按題配對。 [向量圖](paired-accuracy.pdf) · [v3](../evidence/v3-test-unified.json) · [v4](../evidence/v4-competition.json) · [9B](../evidence/9b-math-three-arm-paired.json)

## 同題端到端時間與正確率

![4B v4 的四臂同題軟硬體對照](competition-latency.png)

每個點都取自同一張獨占 RTX 4090 的 162 道 MATH-500 非重疊題，cap 512、batch 1。此處直接用被計時的正確率及整題時間。 [向量圖](competition-latency.pdf) · [同卡計時與判分](../evidence/v4-math500-timing.json)

## 四檔與固定深度階梯

![同權重固定階梯與路由比較](multigear-depth.png)

四個固定深度點與兩個同權重路由點共用同一 checkpoint，另以空心點標出獨立訓練的 v4 二元模型。橫軸為實際解碼均層，縱軸為 534 道內部題的正確率。 [向量圖](multigear-depth.pdf) · [內部同權重對照](../evidence/multigear-internal-accuracy.json)

```bash
python3 docs/report/plot-results.py
```
