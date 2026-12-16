# P4 理科選擇題補採

AMD Radeon API 上的 GLM-5.3-Flash 僅處理前一輪 Qwen3.8-Flash-Next 未通過的 385 道 WebInstruct 訓練題。前一輪已雙驗通過的 376 題、去重排除的題目與 P1 均不送出。

- 優先 233 道原序或換序選錯字母的題，再處理 75 道格式或篇幅未過和 77 道截斷題。
- 模型看不到金標或前一位教師的答案。先驗原序，可見答覆通過後才送換序。兩次均按本地答案核對，原序可見解答按 Qwen tokenizer 限 18–220 tokens。API 上限 1,024，temperature 0，要求關閉 thinking。服務可能仍回報推理用量。只保存可見答覆及核驗中繼資料。
- 查看 progress.json 的 checked、accepted、outcomes 和 updated。收尾時先產生 done.json，再獨立重驗成 audit-final.json。僅在 ready_for_review 為真後，使用 science-glm.review.jsonl 做人工審查。雙驗通過無法證明每一步推理都正確。
- 若服務中斷，先檢查 controller.log 與 exit.code。自本目錄執行 bash run.sh send 會核對原封簽並重用已驗身份的回覆。已加排他鎖與限流退避。此流程不會自動合併到訓練池。
