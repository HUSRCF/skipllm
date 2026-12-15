# P4 中文數學候選複核

[待審檔](zh-aligned.review.jsonl) 收錄 Qwen3.8-Flash-Next 在未提供參考式或答案時生成的 2,598 條中文解答。來源為 [compact/blind.review.jsonl](../compact/blind.review.jsonl)。所有候選仍須人工審閱，保留 `merged=false` 和 `training_eligible=false`。此次沒有改動任何已封存的採樣、測試或訓練資料。GLM 僅提供衝突比對，其生成文字沒有加入候選。舊版純算式仍禁止作為目標。

| 題源 | 原採樣指令 | 評測同型指令 | 合計 |
|---|---:|---:|---:|
| Ape 應用題 | 650 | 649 | 1,299 |
| 合成代數等題型 | 649 | 650 | 1,299 |

生成結束後才切換候選的輸入提示。同一題只留一次，以固定雜湊排序，按題型分層，各題型的兩種提示數相差最多一筆。短指令取自既有的 olympiadbench_prompt，沿用繁體中文指令及 Question 前綴，拼接原訓練題幹。沒有讀取評測題或答案。解答沿用原文，僅把 22 題中的 103 處展示公式收至前一行，逐式比對內容。按 Qwen3.5-9B 的聊天模板重新計數，提示共 212,983 tokens，解答共 265,398 tokens（包含終止符）。數值及格式檢查無法證明中間推導或原標正確。

[隔離清單](ape-consensus-block.jsonl) 保留 52 題的來源、原標及兩模型共同報出的不同數值。這代表共識衝突，不能據此直接改標。此清單無自動失效日。此版建置分別依 ID、來源 ID、NFKC 正規化後移除空白的題幹雜湊拒收，並排除人工標出的殘缺題。後續另建混訓流時也要在選題前用同一份清單核對。未回寫其他實驗的清單。這項檢查不能攔截所有語意改寫。

[配方與檔案摘要](manifest.json) · [逐題修改紀錄](transform-audit.jsonl) · [獨立複驗回執](verified.json)

從本目錄可離線重建和複驗。兩個程式都會拒絕以不同內容覆寫現有回執。

```bash
source ../../env.sh
"$py" -B zh-amd/review-v2/stage.py
"$py" -B zh-amd/review-v2/verify.py
```
