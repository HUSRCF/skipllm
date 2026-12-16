# 重現與核對

## 入庫結果

這個目錄的資料面是可獨立核對的聚合 JSON、配對統計、資料和 checkpoint manifest、進度快照以及圖表。 [機器可讀目錄](evidence/manifest.json)

```bash
python3 docs/report/export-evidence.py --check
python3 docs/report/plot-results.py
```

後者需要既有 Conda 環境中的 Matplotlib。每份 evidence JSON 的 `archive_sha256` 提供入庫完整性核對，`source_sha256` 對應匯出當時的原始實驗檔。manifest 的 `revision_before_report` 是匯出時工作樹的 Git 基礎提交。實際運行使用的程式由各 run 的 code manifest 指認。可在有原始產物的工作站執行 `python3 docs/report/export-evidence.py --remote-status <remote-status.json>` 更新快照。若未帶遠端狀態檔，快照的 DiamondHill 欄位為空。來源分割、題幹與標準答案的 SHA256 大多已在各自配方中預先記錄。

原始資料和大型 checkpoint 依維護者的 run store 定位。路徑前綴在精簡證據中用 `$DATASETS`、`$DIAMONDHILL_REPO`、`$DIAMONDHILL_RUNS` 表示。報告索引中的 `results/` 路徑保留實驗命名。Git checkout 可重建圖與驗證報表，模型重訓需要原始資料、基座及指定算力。

## 研究入口對照

| 工作 | 入口或紀錄 | 重現時應固定 |
| --- | --- | --- |
| 合成閉卷及 Reader 容量 | [主倉](../../README.md)、[容量複驗](../native-reader-12p8-report-replication.md) | 生成種子、實體數、固定路徑、資料曝光和快取模式 |
| Qwen 事後 Reader | [Qwen reader pilot](../qwen35-reader-pilot.md) | base 版本、FineWeb train／dev／audit、reader 初始化與路由頭 |
| 新模型預訓練 | [250M 計畫](evidence/web250m-pair-plan.json)、[Native Reader 訓練](../../native_reader_web_train.py) | 等資料和等訓練時間是兩組對照，重播 heldout 門檻一致 |
| 緊湊資料 | [題庫／判分](../../qwen_math_cot_v2.py)、[後續資料清洗](../../qwen_math_cot_v3.py) | chat template、停止符、rollout cap、保留題號與真值 |
| 原生跳層訓練 | [模型](../../qwen_native_skip.py)、[SFT](../../qwen_native_skip_sft.py) | 靜態、全深和動態 microbatch 同序，固定短／深切點及 loss |
| 原生自由生成 | [評測入口](../../qwen_native_skip_eval.py)、[v3 封存](../../qwen_v3_final_eval.py) | prompt 及 key SHA、cap、checkpoint、路由門檻、判分器版本 |
| 四檔 | [凍結代碼](../../results/qwen35-4b-multiskip-v4-20261206/code/qwen_native_multiskip.py)、[終點診斷](../../results/qwen35-4b-multiskip-v4-20261206/diagnostics/evaluate-terminal.py) | 同權重與獨立權重區分、三門檻、估計與實測走深率 |
| 程式碼與理科採樣 | [Code 採樣](../../qwen_code_rollout.py)、[沙箱判分](../../qwen_code_verify.py)、[跨機分片](../../qwen_code_cluster.py)、[STEM 採樣](../../qwen_webinstruct_rollout.py)、[STEM 核驗](../../qwen_webinstruct_verify.py) | callable／標準 I/O 測例介面、單位與符號等價、三重 SHA256 收據 |
| 9B `gfx90a` 算子與存盤 | [融合算子](../../qwen9b_sft_operators.py)、[成對詞表梯度](../../qwen_replay_vocab.py)、[分塊 AdamW](../../qwen_tiled_adamw.py)、[ZeRO 同步](../../qwen_zero.py)、[滾動存盤](../../qwen_sft_resume.py) | 4096 上下文、雙緩衝 FP32 狀態搬移、原地 all-gather 與讀回雜湊校驗 |
| 9B 最終資料流 | [分割](evidence/9b-data-split.json)、[已 token 化 manifest](evidence/9b-data-tokenized.json) | 197,500 份合格軌跡、4097 個資料欄位含右移位置、各域等題級配置 |

Science／Code 的標準預處理包含指定單位、答案型別確認、數學格式歸一、測例入口及參考解重跑。依 train 資料保留題目和通過軌跡。在數學生成的輸入、completion 邊界使用分別 tokenization，連接後只對回答正文與終止 token 計算標籤；跨題 pack 若啟用則以正確 seq lengths 和隔離卷積取得同樣的歷史。 [訓練資料系譜](methods-and-data.md)

## 9B 評測交接

實際運轉入口放在原始 run store `results/qwen35-9b-stage2-eval-20261209/`。其中 `pull-checkpoint.sh` 先等完訓收據、使用可續傳的 rsync，再驗證 `final.pt`、`done.json`、`design.json` 和終點 sub-val SHA256。Static24 和 Dynamic 皆用 Stage 1 終點初始化。Native32 SFT 由原版 base 啟動，權重抵達後沿用同一評測計畫。

重跑應使用被評臂的 `evaluation-plan.json` 和同版 `qwen_native_skip_eval.py`。每份 shard 的 `decode-recipe.json` 記錄有效權重路徑、門檻、版本、cap 和 prompts SHA。相同配方允許從 `in-progress.jsonl` 接續，出版前要有 `raw.jsonl` 及匹配的 ID 順序。設計切點、資料 SHA 或精度變動要用新輸出目錄。Canonical 補集評分依賴已完成主集的同臂審計。 [9B 評測計畫](evidence/9b-evaluation-plan.json)

| 工作環境 | 本輪實況 |
| --- | --- |
| 本機 RTX 4090 | CUDA PyTorch 2.11.0、Transformers 5.12.1、FLA 0.6.0，BF16。使用 GPU UUID 分片，一卡一份模型。 |
| DiamondHill MI250 | ROCm PyTorch 2.12.0a0、Transformers 5.16.0.dev0、FLA 0.6.0，BF16。BDF 映射到 HIP，訓練 DP4，準確率解碼由獨立 GCD 分片。 |
| 其他教師採樣 | Precision W7900、X570 R9700、AIMAX 395 等以已啟動的 hipfire 或對應 conda 生態採樣，驗收由集中判分統一執行。 |

9B 4090 獨占比較對同一 48 題做 CPU／GPU 換入換出，計時前確認卡上作業，速度由 prefill 起算至生成停止。VRAM 約 17–18 GiB 的一份 32L BF16 權重與快取，適合一張 24 GiB 4090。Static24 的實測常駐約 14 GiB。多模型常駐和分片 DP 是不同部署方式。 [48 題規格](evidence/9b-timing-plan.json) · [批次資源測試](evidence/9b-batch-probe.json)

## 稽核後仍應注意的範圍

| 風險 | 記錄與處理 |
| --- | --- |
| 原始判分器與訓練驗收規則不一致 | 保留原始分數，對原輸出重算統一判分及配對差。修純文字 \LaTeX 金標、千分位、緊湊根式及可核驗等價形式。 |
| 開發閾值洩漏 | v2 舊 pilot 診斷有同面板校準，正式 v3 用預先鎖定 sub-val 門檻。五臂反事實及 GSM8K 專項註明校準資料，區間限於既定統計口徑。 |
| 資料來源污染 | 265 題隔離名單同時比題號與同題幹；選擇題和殘缺標籤重新過濾。最終核查是有限的精確及近似比對。 |
| 換裝置與 BF16 | 相同確認題有少量 token、路由、分數差異，完整報表保留裝置來源。正式時延只在獨占同卡比較。 |
| 數值精度與存盤 | 訓練 launch 記錄 optimizer offload、攤分方式、FP32 master 恢復、寫檔重試及 rolling 代號。GPU ordinal 先經 UUID／BDF 對照。 |
| 評測模板與截斷 | 報告同一 cap 的 matched 結果，保留格式錯誤、截斷、數值差和未決狀態。跨代資料量與 cap 同時變動時，另報相同 cap 前綴。 |

[統一判分](evidence/v3-test-unified.json) · [重播稽核](evidence/v3-replay-audit.json) · [多域快照](evidence/9b-progress-snapshot.json)

## 9B 四檔評測

四檔訓練完成後，評測入口讀取訓練目錄的 `complete.json`、`plan.json`、`code/SHA256SUMS` 和 `four-gear/` 下的 `final.pt`、`done.json`、`design.json`、`subval-step-1958.json`。使用現場封存的四檔模型程式與原 9B 題單。可用 `--training` 指定已回收的訓練目錄，輸出預設在該目錄的 `evaluation/`。

```bash
conda run -n aris-vllm python qwen_9b_multiskip_eval.py prepare
conda run -n aris-vllm python -u qwen_9b_multiskip_eval.py decode
conda run -n aris-vllm python -u qwen_9b_multiskip_eval.py timing
```

三元門檻取自最終 sub-val，並與模型權重及開發集雜湊一同封存在 `locked-tau-star-9b-four-gear.json`。`decode` 的兩個臂可用 `--arm four-gear-online` 或 `--arm four-gear-full` 個別續跑。計時重用原 48 題，每 8 題隨機輪換 CPU 上的模型，單張 4090 每次只載入一份權重。報表記錄整題均值、P50、P90、純解碼毫秒／詞元及 20／24／28／32 層使用量。兩輪全軌跡版（`9B-v2`）的共享訓練排程生成、正式代碼快照、跨尺度五點補充、`DP8` 融合分攤＋雙側分段解凍探針（`L13–20`）以及 `9B-P4` 主實驗排程與 129 頁軟離線健康門控分別保存於 [排程腳本](../../results/qwen35-9b-v2-20261212/ops-probes/code-formal/qwen_9b_v2_schedule.py)、[正式啟動腳本](../../results/qwen35-9b-v2-20261212/ops-probes/run-formal.sh)、[跨尺度補充](../../results/qwen35-9b-v2-20261212/supplement.py)、[消融紀錄](../../results/qwen35-9b-v2-20261212/ablation-20261214/README.md)、[L13–20 探針與 DP8 基準](../../results/qwen35-9b-v2-20261212/ablation-20261214/branch-l13-20-20261215/BENCHMARK.md) 與 [P4 主線規劃](../../results/qwen35-9b-v2-20261212/ablation-20261214/p4-main-20261216/progress-20261216/PLAN.md)。
