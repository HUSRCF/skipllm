# 9B 配額補測、首輪比較與候選語料

2026 年 12 月 14 日，芝加哥時間。在 dd 進入本目錄執行 `python -B day-status.py` 可讀取兩機進度。離線可用 `--local`。時間估計採用各臂訓練日誌自起跑的平均秒數，包含已發生的驗證與存檔等待，無法預測後續 I/O。

## 本機順序

| tmux | 工作 | 進度或收據 |
| --- | --- | --- |
| native-v2-main | Native32 v2 的 4,337 題與 EvalPlus 542 題，各以 512 和 1024 為上限 | [本機進度](../evaluation-v2-controls/arms/native32/progress.json) |
| v2-bell-1214 | 原 v2 四檔權重的固定配額補測，24 個分片 | [輸入指紋](bell-quota/inputs.json)，最終見 bell-quota/paired.json |
| v2-patch-1214 | 原版 9B 採集理科選擇題，每題原序與輪換各一次 | [候選清單](development/p4/plan.json)，最終見 development/p4/completed.json |
| v2-epoch-1214 | 兩份第 1,958 步權重回傳，P1 鎖門檻，Online 和 Full 評測 | [首輪預先固定的設定](epoch-one/preregistered.json)，見 epoch-one/controller.log |

Native32 已有同權重、同題目與同上限的 [SciBench](../gpqa-diagnosis/replica-4090-native-scibench/complete.json) 與 [GPQA-Diamond](../gpqa-diagnosis/replica-4090-native-gpqa/complete.json) 回執，分別為 296/580 與 87/198。重新核對兩個計畫、權重和 audit 的 SHA256，並對照完整理科面板的提示與答案鍵。新匯總以引用保留這兩份原始資料，見 ../evaluation-v2-controls/native32-primary-complete.json（待兩項新評測完成）。

新配額的中段聯合進入率是 62%、36%、9%，開發集期望出口比例為 38%、26%、27%、9%，即 24.28 層。固定以原數學開發集校準一次，保留實測各域均深，不會根據公開題目回調。與原始 v2、前次中檔配額及 v1 高算力點均做配對。既有 [P0](middle-quota/paired.json) 淨增 34 題，整體雙側精確 McNemar p=0.193。英文數學奧賽淨減 15 題（36 勝、51 負，p=0.133），中文數學淨增 31 題（p=0.061）。切片為探索性分析。這些比較無法單獨分離深層占比、詞元位置與生成歷史的影響。

## 首輪控制

兩份排程首 1,958 步的 125,312 筆監督索引逐筆相同，重播索引全程相同。兩臂同為 DP4，沿用 3,916 步的學習率曲線。tail1 的 Tail、最終 norm 與路由器為 1.0×，short 為 2.333×。第二輪才開始有軌跡差異。第 400 步 tail1 / short 驗證 CE 分別為 20L 0.419304 / 0.428702、32L 0.186545 / 0.189358、交錯 0.231679 / 0.237585。

監看器每 120 秒查一次原子發布的權重與驗證檔，最多查 570 次。兩份都通過 SHA256、架構、步號與訓練設定驗證後，以 [P1](development/plan.json) 無標籤提示在各自權重上跑全深貪心生成。四域各 64 題，域內每個解碼位置等權，各域總權重 25%。按嚴格大於和條件存活子集，依序找最接近 48%、30%、12% 聯合通過率的門檻，記錄 BF16 打結造成的偏差。保留原數學開發集門檻供查驗。兩個門檻檔都鎖定後才啟動理科、EvalPlus 與競賽數學。先比較 Online，再比較 Full，配對方向為 tail1 減 short。兩組均採用 P1 規則，各自產生的開發集詞元可能不同，應報實測均深。另與原 v2 數學校準工作點比較時，須標示校準方法和訓練長度的差異。全程不執行 GSM1k 評測。

## P4 隔離區

**禁止直接以原版 zh-math.verified.jsonl 訓練。** [隔離紀錄](development/p4/QUARANTINE-ZH.md) 說明了保留原檔的原因。算式單獨驗算成功不代表具備中文推導。新採集使用 [獨立清單](development/p4-zh-v2/plan.json)，舊算式與標準答案不傳給模型。

按加入後總量 129,916 題計算，1.5% 和 2% 各取 1,949 和 2,598 題。只建候選庫，沒有合入現有訓練流。

* 中文採用 [Calc-ape210k](https://huggingface.co/datasets/MU-NLPC/Calc-ape210k) 的 original-splits/train。依原始等式重建短算式，逐步做有理數核算，並與來源答案對照。中英文題幹都做排重。這些以基礎多步應用題為主，算術通過不保證語意或量綱正確，也不能視作中文競賽題的代表。
* 選擇題源於既有 WebInstruct-verified 與 [AI2 ARC](https://huggingface.co/datasets/allenai/ai2_arc) 訓練分區。保留四選一題，重新排列後答案位置必須改變。原序、換序兩次均需由 9B 自行寫出正確字母，原序軌跡另驗長度與格式。未達數量時回報缺口。選項一致性檢查不保證每個推導都正確，合入前仍需抽核。兩套外部來源版本與檔案摘要見 development/source、development/arc-registry.json。
* 比對 125,369 題原池、開發與留出集、隔離清單、EvalPlus 與新候選之間的重複。GSM1k 僅從獨立公開來源的題幹欄產生排重特徵，封存題單、答案鍵與成績均未使用。字面和 n-gram 過濾不能排除所有跨語言或語義改寫。

中斷時先讀取各工作日誌與 tmux 狀態。對應的續跑命令為 `bash ../evaluation-v2-controls/start-native.sh`、`bash queue-bell.sh`、`bash development/queue-p4.sh` 及 `bash monitor-epoch.sh`。若輸入雜湊不符，請保留前次產物，改用獨立目錄核對差異。


## 08:51 更新

* [自動對帳](DAY-RESULTS.md) 由 `v2-paired-1214` 依各面板判分回執更新。Native32 兩代與四檔全深兩代依 ID 配對。新配額除統計英文數學奧賽的 674 題淨變化，也回查前次 51 道由對轉錯的題目中實際救回幾題。兩者含義不同。
* `v2-zh-1214` 已排在理科雙驗之後。原版 9B 使用明確的中文提示，批次只讀題幹。2,598 道原應用題與 1,881 道本機按參數生成的 40 類初高中代數、函數與數列題分開驗收。兩池各取 1,299 條。後者是合成練習，與真實中文競賽原題的分布有差異。題幹比對沿用既有規則，舊訓練、開發、公開留出與新增資料皆納入比對。
* 只接受自然終止、有數學步驟、推導正文至少 15 個漢字、末行只有 #### 與精確有理數的輸出。兩池都不以舊算式補缺。全數收齊後用 `bash -c 'source development/env.sh && "$py" -B p4-zh-v2/check.py --completed'` 核對。通過者只進入人工審閱候選，推導正確性仍需抽查。
* 理科雙驗原腳本已按優先順序選取。WebInstruct 的 992 題和 ARC-Challenge 的 959 題通過兩次字母和格式核驗後先選，1,845 道 ARC-Easy 只補餘額。未依教育程度篩選，不能把 WebInstruct 子集全部標作大學難度。
* P1 的中文題幹配有英文格式指令。四域按輸入來源等權，不等於生成的語言也等權。原訂校準與評測仍維持不變。
