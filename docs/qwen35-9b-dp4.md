# DiamondHill Qwen3.5-9B 四卡自蒸餾

探針在 HIP 0–3 上測 `dyn20_32` 的實際訓練更新。從 DP8 探針載入相同的 BF16 權重與資料，沿用獨立詞表頭、長度 1,024 的 FineWeb 重播和三路損失。四卡每步處理 32 題數學與 4 列 FineWeb。啟用 `--accumulation 2` 後，每步處理 64 題與 8 列，對齊 DP8 的全域批量。[四卡入口](../results/diamondhill-perf/rocm/qwen35-9b-dp4/probe.py)

原版 ZeRO-1 在第一次更新整批轉換 FP32 梯度時耗盡顯存。分塊 GPU AdamW 保留 FP32 主權重和動量，為主機上的狀態逐塊配置 GPU 工作空間，使用與 DP8 相同的 fused AdamW。原版及雙緩衝 CPU AdamW 都曾遇到 SIGBUS。雙緩衝停用層重算的一組短測完成了 6 步。[分塊實作](../results/diamondhill-perf/rocm/qwen35-9b-dp4/offload.py) · [初輪原始紀錄](../results/diamondhill-perf/rocm/qwen35-9b-dp4/runs/)

核心日誌記錄了多次主機記憶體不可修正錯誤，重複指向 `MC0 csrow3 channel4`。其中 PID 312000 與匯入 PyTorch 時收到 SIGBUS 的 rank 1 完全對上。停用層重算時，15.5 GiB 的 GPU 優化器狀態預算也另行觸發了 OOM。後續短測採 9 GiB。[核心日誌摘錄](../results/diamondhill-perf/rocm/qwen35-9b-dp4/runs/host-memory.log) · [匯入失敗紀錄](../results/diamondhill-perf/rocm/qwen35-9b-dp4/runs/d/matched-global/01-gpu-tiled-no-checkpoint/train.log)

## 對齊 DP8 全域批量

以 9 GiB GPU 優化器狀態預算加頁鎖定主機狀態，保留詞表投影重算。每個 DP4 比較臂均計時 105,728 個輸入位置、74,045 個有效監督 token。

| 累積 | 題／步 | FineWeb 列／步 | 輸入位置/s | 監督 token/s | 峰值保留 GiB/卡 |
| --- | ---: | ---: | ---: | ---: | ---: |
| DP4，停用層重算 | 32 | 4 | 1,196.5 | 837.9 | 61.80 |
| DP4 累積加倍，全層重算 | 64 | 8 | 1,300.8 | 911.0 | 55.81 |
| DP4 累積加倍，停用層重算 | 64 | 8 | 1,570.2–1,578.7 | 1,099.7–1,105.6 | 61.80 |
| 原 DP8 參考 | 64 | 8 | 2,944.8 | 2,062.1 | 58.47 |

DP4 累積加倍將同一批位置與監督量的更新次數從八次降到四次，吞吐增加 31.2%–31.9%。同為累積加倍時，停用層重算比全層重算快 20.7%–21.4%。這三個相同批量的 DP4 配對臂逐步訓練指標與期末權重抽樣雜湊一致。批量相同的 DP8 參考使用獨立計時窗。[原 DP4](../results/diamondhill-perf/rocm/qwen35-9b-dp4/runs/e/same/01-gpu-tiled-no-checkpoint/benchmark.json) · [層重算配對](../results/diamondhill-perf/rocm/qwen35-9b-dp4/runs/f/matched-global/)

初輪四卡每步 16.74–16.83 秒。以 89,562 題、64 題／步估算，兩輪約 13 小時。後續的雙緩衝配對及正式入口保存與接續結果見下方。

## 同批次比較

| DP4 配置 | 輸入位置/s | 監督 token/s | 峰值保留 GiB/卡 |
| --- | ---: | ---: | ---: |
| 分塊 GPU AdamW，全層重算 | 959.3 | 668.2 | 55.74 |
| 分塊 GPU AdamW，僅長度超過 640 時重算 | 1,080.4 | 752.5 | 60.01 |
| 雙緩衝 CPU AdamW，停用層重算 | 1,173.8 | 817.6 | 52.56 |

六步取後四步，各組處理 53,504 個輸入位置及 37,269 個監督 token。兩個 GPU AdamW 配方的逐步指標及期末抽樣權重雜湊相同。CPU 和 GPU fused AdamW 各自通過 rank 間權重抽樣一致性檢查。[GPU 對照](../results/diamondhill-perf/rocm/qwen35-9b-dp4/runs/c/arms/) · [CPU 量測](../results/diamondhill-perf/rocm/qwen35-9b-dp4/runs/b/arms/02-pipelined-no-checkpoint/benchmark.json)

## 逐段調優

使用 64 題加 8 列 FineWeb 的批量。第一條的 CUDA event 讀數顯示，詞表投影與 loss 的前向及重算每次更新約 0.90–1.09 秒（分 rank 中位數），ZeRO 本地更新加權重同步約 2.74 秒。詞表區間涵蓋部分模型前向，時段不可直接相加。[時間原始紀錄](../results/diamondhill-perf/rocm/qwen35-9b-dp4/runs/g/matched-global/01-gpu-tiled-profile/)

數學批次將 BF16 投影交給 checkpoint，反向只重算原 FP32 loss。FineWeb 維持原詞表重算，全程沿用 128 位置分塊。同批次由 **1,580.7 升至 1,630.5 輸入位置／秒（+3.1%）**。兩臂逐步指標與期末權重抽樣雜湊一致，峰值保留顯存皆約 **61.80 GiB／GCD**。接手入口將保留投影限制在最多 512 個監督位置的數學微批，涵蓋這份探針的全部 2,048 題。[保留數學投影](../results/diamondhill-perf/rocm/qwen35-9b-dp4/runs/g/matched-global/02-gpu-tiled-save-math-projection/)

把分塊增至 256 位置可達 **1,669.3 輸入位置／秒（+5.6%）**、**61.86 GiB／GCD**。它改變了更新後的權重雜湊，五步中交錯 CE 的最大絕對差為 **0.01344 nats**。128 位置配方可用於要求原有訓練軌跡的比較。[256 位置分塊](../results/diamondhill-perf/rocm/qwen35-9b-dp4/runs/g/matched-global/03-gpu-tiled-chunk256/)

在數學批次額外保留 FLA 前向中間量，每 rank 共命中 3,120 次。逐步訓練指標與期末抽樣權重維持一致，這次吞吐為 **1,605.4 輸入位置／秒**，相較只保留詞表投影下降約 1.5%。[數學 FLA 路徑](../results/diamondhill-perf/rocm/qwen35-9b-dp4/runs/j/matched-global/)

掃描 45 個 9B 詞表和 SwiGLU 的 BF16 GEMM 形狀，得到 25 個在兩組輸入逐位元相同的較快解法。128 位置詞表塊的輸入梯度 GEMM 由 **4.55 降至 3.62 ms**，權重梯度由 **4.98 降至 4.43 ms**。只換 GEMM 表的整步吞吐為 **1,658.3 輸入位置／秒（+4.9%）**，峰值保留 **61.86 GiB／GCD**。逐步訓練指標與期末抽樣權重雜湊均一致。[GEMM 表與掃描](../results/diamondhill-perf/rocm/qwen35-9b-dp4/runs/i/scan/) · [DP4 量測](../results/diamondhill-perf/rocm/qwen35-9b-dp4/runs/i/matched-global/)

將四次 ZeRO 參數廣播改成一次原地 all-gather。沿用四份原始分片順序，只需補三個 BF16 元素。ZeRO 本地更新加同步由 **2.74 降至 2.69 秒／步**，整步吞吐為 **1,596.6 輸入位置／秒（+1.0%）**，顯存與數值一致。預算 B1 數學微批的路由長度，搭配保留詞表投影時得 **1,608.4 輸入位置／秒**，這次比只保留詞表投影慢 1.3%。[原地 all-gather](../results/diamondhill-perf/rocm/qwen35-9b-dp4/runs/h/matched-global/) · [路由長度](../results/diamondhill-perf/rocm/qwen35-9b-dp4/runs/k/matched-global/)

將 GEMM 表與數學投影保留併用時，四卡達 **1,675.0 輸入位置／秒（+6.0%）**、**1,173.1 監督 token／秒**、**15.78 秒／步**，峰值保留 **61.88 GiB／GCD**。暖機後四步均使用與基線相同的 105,728 個輸入位置與 74,045 個監督 token。逐步訓練指標與期末權重抽樣雜湊一致。以先導的平均步時估算，89,562 題跑兩輪約 **12.3 小時**。[本輪比較總表](../results/diamondhill-perf/rocm/qwen35-9b-dp4/runs/sft-optimization-summary.json)

## 重疊 AdamW 狀態傳輸

四卡維持 64 題加 8 列 FineWeb 的全域批量與上一輪的 GEMM 表。雙緩衝版讓三條 GPU 串流分別執行 FP32 狀態上傳、fused AdamW、狀態寫回。同一緩衝在寫回完成後才供下一塊使用。每卡仍保留 9 GiB 的 GPU AdamW 狀態，每個分塊維持 64 MiB。[優化器實作](../qwen_tiled_adamw.py)

正序配對各取暖機後四步，整步吞吐由 **1,675.6 提至 1,776.0 輸入位置／秒（+6.0%）**，峰值保留顯存由 **61.88 升至 62.05 GiB／GCD**。四個 rank 的本地 AdamW 中位數由 **2.29–2.45 降至 1.45–1.48 秒／步**。反序配對的本地更新由 **2.37–2.47 降至 1.54–1.55 秒／步**，整步吞吐為 **1,641.3 → 1,570.4（−4.3%）**。因此原配方維持整步吞吐基準，雙緩衝保留為本地 AdamW 的加速選項。[正序配對](../results/diamondhill-perf/rocm/qwen35-9b-dp4/runs/m/matched-global/) · [反序配對](../results/diamondhill-perf/rocm/qwen35-9b-dp4/runs/q/matched-global/)

每 rank 驗證了 12 次更新與第 6 次更新後的儲存接續，BF16 權重及 FP32 狀態均逐位元一致。此輪完成的全模型配對中，逐步訓練指標與期末抽樣權重均與同一份參考吻合。[本輪稽核總表](../results/diamondhill-perf/rocm/qwen35-9b-dp4/runs/adamw-pipeline-summary.json)

FineWeb 三路全面保留 BF16 詞表投影時，第 2 步的反向在嘗試配置 1.89 GiB 時遇到顯存不足。第一步的訓練指標與基線一致。[完整保留的失敗紀錄](../results/diamondhill-perf/rocm/qwen35-9b-dp4/runs/m/matched-global/03-gpu-tiled-save-math-projection-and-replay/train.log)

HIP 0–3 都連在 NUMA node 0。強制綁定 CPU 與記憶體到該節點時，串行與雙緩衝的整步吞吐分別為 **1,492.1** 與 **1,435.9 輸入位置／秒**，低於各自未綁定的同批次讀數。[NUMA 對照](../results/diamondhill-perf/rocm/qwen35-9b-dp4/runs/n/)

三緩衝與每路最多保留 256 個 FineWeb 投影位置的版本都完成了五步，訓練指標及末步抽樣權重與參考一致。兩組各自量得 **1,486.3／1,494.7 輸入位置／秒**、**62.27／62.40 GiB／GCD**。這兩次量測之間的主機負載有波動，數字用於顯存和數值核對。[三緩衝](../results/diamondhill-perf/rocm/qwen35-9b-dp4/runs/o/) · [限制 FineWeb 投影保留量](../results/diamondhill-perf/rocm/qwen35-9b-dp4/runs/p/)

### 同一步交叉比較

每輪先用雙緩衝暖機兩步，接著在 12 個更新中輪換串行搬移、雙緩衝、雙緩衝加 ZeRO 同步重疊。三輪使用不同起始模式，使同一個訓練步在每種模式下各量一次。各臂共用相同大小的暫存區與 9 GiB GPU 狀態預算。重疊模式允許 FP32 狀態寫回延續到 BF16 權重同步後，再於 ZeRO 更新返回前等待完成。量測在每個 rank 的 ZeRO 同步入口檢查寫回進度。[切換與計時](../results/diamondhill-perf/rocm/qwen35-9b-dp4/adam_crossover.py) · [優化器實作](../results/diamondhill-perf/rocm/qwen35-9b-dp4/offload.py)

| 模式 | 本地 AdamW 秒／步 | 含 ZeRO 同步秒／步 | 完整秒／步 | 輸入位置／秒 |
| --- | ---: | ---: | ---: | ---: |
| 串行 | 2.482 | 2.726 | 15.814 | 1,785.1 |
| 雙緩衝 | 1.472 | 1.717 | 14.851 | 1,900.9 |
| 雙緩衝加同步重疊 | 1.474 | 1.719 | 14.811 | 1,906.0 |

每種模式的完整時間均由相同 12 個步號重組，包含 338,752 個輸入位置、240,430 個監督 token。前兩個時間欄先取各步最慢 rank，再跨步平均。雙緩衝在 12／12 個步號快於串行，整步時間差中位數為 1.01 秒，吞吐提高 **6.49%**。重疊版與雙緩衝的平均差為 0.04 秒。以此計時入口的 compute stream 同步為界，48 次 ZeRO 入口抽查均顯示 FP32 狀態寫回已完成。三輪峰值保留均為 **62.51 GiB／GCD**。

首步的 136,916 個梯度抽樣值、72 個路由遮罩、逐步指標、末步權重抽樣及留出評分均一致。各 rank 的 12 步優化器比對也包含第 6 步接續，BF16 權重與 FP32 狀態逐位相同。四卡吞吐短測優先採 `gpu-tiled-save-math-projection-pipeline`，完整長跑速度仍待驗證。[配對總表](../results/diamondhill-perf/rocm/qwen35-9b-dp4/runs/adam-crossover-summary.json) · [原始紀錄](../results/diamondhill-perf/rocm/qwen35-9b-dp4/runs/aa/matched-global/)

### 固定排程與完整狀態核對

雙緩衝與串行各連續跑 28 步，取暖機後 24 步。每臂處理 673,408 個輸入位置及 475,053 個監督 token。沿用 HIP 0–3、9 GiB GPU 優化器狀態預算及原 25 項 GEMM 表。

| 排程 | 輸入位置／秒 | 秒／步 | 最慢 rank 的 AdamW 中位數（秒） | 峰值保留 GiB／GCD |
| --- | ---: | ---: | ---: | ---: |
| 串行 | 1,824.8 | 15.376 | 2.485 | 62.44 |
| 雙緩衝 | 1,941.3 | 14.453 | 1.473 | 62.80 |

雙緩衝吞吐提高 **6.38%**，24／24 個計時步均較快，配對時間差中位數為 0.98 秒。後 12 步的吞吐增益為 6.50%。訓練指標逐步一致，首步梯度抽樣、路由遮罩及留出評分也相同。

`--audit-final-state` 在計時與留出評估結束後，逐張量計算 SHA-256。四個 rank 的完整模型權重各為 17.92 GB，兩個排程間及各 rank 間雜湊均一致。合計 107.55 GB 的四個 FP32 優化器分片，也各自與另一個排程的同 rank 分片吻合。核對涵蓋主權重、一階與二階動量及步數。記錄包含雜湊、張量數量及位元組數。[配對總表](../results/diamondhill-perf/rocm/qwen35-9b-dp4/runs/adam-continuous-summary.json) · [原始紀錄](../results/diamondhill-perf/rocm/qwen35-9b-dp4/runs/ab/matched-global/) · [驗證程式](../results/diamondhill-perf/rocm/qwen35-9b-dp4/final_state_audit.py)

### FP32 狀態搬移分塊

以 9B DP4 實際復原點的四份分片取得參數形狀與群組，重建 9 GiB GPU 常駐狀態與約 16 GiB／rank 的頁鎖定主機狀態，單獨計時 AdamW。每次量測取四 rank 中最慢者，再按配置取中位數。重新配置串流的第一輪中，同樣的 64 MiB 雙緩衝量到 **1.495–2.144 秒**。固定每 rank 的上傳與寫回串流後，四個 64 MiB 基準點收斂至 **1.483–1.487 秒**。[掃描程式](../results/diamondhill-perf/rocm/qwen35-9b-dp4/adam_tile_scan.py) · [掃描紀錄](../results/diamondhill-perf/rocm/qwen35-9b-dp4/runs/ae/adam-tile-summary.json)

固定串流的正反序掃描，16／32／48／64／96／128 MiB 雙緩衝中位數分別為 **1.545／1.514／1.572／1.485／1.548／1.642 秒**。64 MiB 三緩衝為 **1.477 秒**，比雙緩衝少 8 ms，配置顯存多約 0.19 GiB／GCD。正式配方沿用 64 MiB 雙緩衝。[四 rank 原始紀錄](../results/diamondhill-perf/rocm/qwen35-9b-dp4/runs/ae/fixed-streams/)

維持 64 MiB 雙緩衝，以同一組 HIP 串流交錯比較 PyTorch 複製、`hipMemcpyBatchAsync` 與直接逐次呼叫 `hipMemcpyAsync`。各候選分別與當輪 PyTorch 對照比較，每臂取 12 次更新。批次提交為 **1.517 → 2.511 秒（增加 65.5%）**，直接呼叫為 **2.164 → 2.170 秒**。兩個候選各在四 rank 上完成五步數值測例，BF16 權重及全部 FP32 狀態逐位元一致。吞吐讀數只涵蓋優化器，候選保留在實驗程式。[完整結果](../results/diamondhill-perf/rocm/qwen35-9b-dp4/runs/ae/adam-tile-summary.json) · [HIP 複製候選](../results/diamondhill-perf/rocm/qwen35-9b-dp4/adam_batch_copy.py) · [於獨立程式副本套用的測試補丁](../results/diamondhill-perf/rocm/qwen35-9b-dp4/adam-copy-override.patch)

## 現行雙緩衝配方的整步計時

在 HIP 0–3 以 CUDA event 量測現行配方，取 5 步中的後 3 步，對四個 rank 的樣本取中位數。數學前向與反向分別為 **3.97、6.37 秒／步**，FineWeb 為 **0.73、2.28 秒／步**。梯度裁切為 **124 ms／步**，AdamW 與權重同步合計 **1.84 秒／步**，其中權重同步占 **276 ms**。FineWeb 的詞表前向與重算合計 **374 ms**，已包含在 FineWeb 前反向讀數內。[逐步逐 rank 計時](../results/diamondhill-perf/rocm/qwen35-9b-dp4/runs/ah/stage-timing-summary.json)

### ZeRO-1 分片裁切與權重同步

每個 rank 只計算自己會更新的參數範數。在四個 rank 之間歸約 431 個 FP32 範數，再按原參數順序算全域裁切係數。裁切只寫入本地優化器會讀取的梯度。參數更新後，以一次原地 all-gather 同步四份 BF16 權重，合計填補 3 個元素。首步重建的完整範數向量與原版逐位元一致。[梯度裁切](../results/diamondhill-perf/rocm/qwen35-9b-dp4/shard_clip.py) · [原地權重同步](../results/diamondhill-perf/rocm/qwen35-9b-dp4/zero_sync.py)

HIP 0–3 依序跑基準、候選、基準，各取 7 步中的後 5 步，皆計時 **138,112 個輸入位置與 98,161 個監督 token**。吞吐依序為 **1,834.49／1,857.16／1,844.16 輸入位置／秒**，候選比兩輪基準合計快 **0.97%**，比更快的基準快 **0.70%**。梯度裁切中位數由兩輪基準的 **123.81、123.76 ms** 降至 **31.69 ms**，權重同步則由 **267.31、279.42 ms** 降至 **227.08 ms**。三臂峰值保留均為 **62.05 GiB／GCD**。

逐步指標、路由、裁切前梯度抽樣、留出集、完整模型與四份 AdamW 狀態全部一致。這組比對包含分段計時，候選可用調優入口的 `--arms gpu-tiled-save-math-projection-pipeline-shard-clip-allgather-profile` 重跑。[配對結果與雜湊稽核](../results/diamondhill-perf/rocm/qwen35-9b-dp4/runs/ah/stage-timing-summary.json) · [原始紀錄](../results/diamondhill-perf/rocm/qwen35-9b-dp4/runs/ah/paired/)

## DDP 梯度桶與路由集合操作

沿用 25 項 GEMM 表、數學投影保留與串行分塊 AdamW，四卡依序跑 25、128、128、25 MiB 梯度桶。25 → 128 MiB 將重新建桶後的數量從 **186 降至 82**。DDP 記錄的反向通訊未重疊時間（四 rank 中位數）由 **192–199 降至 164–174 ms**，整步吞吐正序 **1,520 → 1,586**、反序 **1,638 → 1,642 輸入位置／秒**。各桶大小重跑可還原各自的數值，但兩個桶大小的期末抽樣權重不同，交錯 CE 最大差為 **0.01565 nats**。比較配方仍使用 25 MiB。[四臂配對](../results/diamondhill-perf/rocm/qwen35-9b-dp4/runs/r/matched-global/)

路由目標的提早收集在 oracle 路徑算完短、深輸出後發送 all-gather，與交錯 Reader 前向重疊。線上路由沿用相同的集合操作與順序。四 rank CPU 重播涵蓋不等長、部分空白及全空白的標籤陣列，路由 loss 和梯度逐位元一致。9B 短測中每 rank 80 次數學微批有 **33–38 次**提早發送，逐步指標及期末抽樣權重與原版相同。這次配對整步吞吐為 **1,566 對 1,633 輸入位置／秒**，比較配方維持原路由收集。[路由探針](../results/diamondhill-perf/rocm/qwen35-9b-dp4/route_gather.py) · [整步配對](../results/diamondhill-perf/rocm/qwen35-9b-dp4/runs/t/matched-global/)

GEMM 補掃納入 FineWeb 固定 **397 位置**的交錯 Reader、數學尾塊及 4096 維注意力投影。新增 **96 個形狀、74 個通過兩組輸入逐位元檢查的解法**。合併的 99 項表對照原 25 項表，整步吞吐 **1,566 對 1,574 輸入位置／秒**，逐步指標及期末抽樣權重一致，峰值均為 **61.88 GiB／GCD**。延續原 25 項表做為同批次基準。[GEMM 掃描及整步配對](../results/diamondhill-perf/rocm/qwen35-9b-dp4/runs/s/) · [本輪核對總表](../results/diamondhill-perf/rocm/qwen35-9b-dp4/runs/ddp-route-gemm-summary.json)

## 三路 Tail 合併

同一輪依序比較分路、線上三路合併、線上三路合併但保留原投影形狀、再加上 oracle 的深淺兩路合併，最後重跑分路。每臂先跑同一份留出面板（32 題數學、8 列 FineWeb），再計時暖機後四個更新。每臂計時 **105,728 輸入位置、74,045 監督 token**。各臂另比對了首步 DDP 歸約後、裁切前的梯度抽樣。

| Tail 配置 | 輸入位置/s | 首步梯度相對 L2 差 | 留出交錯 CE 差（nats） | 峰值保留 GiB/GCD |
| --- | ---: | ---: | ---: | ---: |
| 分路，首輪 | 1,584.5 | 0 | 0 | 61.88 |
| 線上三路合併 | 1,607.3 | 0.86% | +0.00204 | 61.95 |
| 線上合併，投影分路 | 1,607.7 | 0.27% | −0.00710 | 61.97 |
| 線上合併及 oracle 深淺兩路合併 | 1,744.5 | 3.73% | −0.01092 | 61.94 |
| 分路，末輪 | 1,705.3 | 0 | 0 | 61.88 |

兩個分路臂的首步梯度抽樣、終點抽樣權重及留出評分一致。oracle 候選每 rank 合併了 **33–38** 對深淺 Tail，比相鄰分路快 **2.3%**，定為需要長程驗證的候選。主比較沿用分路 Tail。[尾段配對與梯度抽樣](../results/diamondhill-perf/rocm/qwen35-9b-dp4/runs/u/matched-global/) · [候選實作](../results/diamondhill-perf/rocm/qwen35-9b-dp4/tail_probe.py)

### 12 步複驗與首步路由核對

在 HIP 0–3 依序執行分路、完整合併、合併但保留原投影尺寸、分路。每臂更新 12 步，排除前兩步暖機後，計時區間均處理 **279,104 個輸入位置、197,540 個監督 token**。完整合併和分投影兩臂同時涵蓋線上三路及 oracle 深淺兩路，後者每個 rank 合併 90–100 次。

| Tail 配置 | 輸入位置／秒 | 秒／步 | 相對兩輪分路 | 首步梯度相對 L2 差 | 首步路由差異位置 | 末步留出交錯 CE 差（nats） | 峰值 GiB／GCD |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 分路，首輪 | 1,748.6 | 15.96 |  | 0 | 0 | 0 | 62.43 |
| 完整合併 | 1,819.2 | 15.34 | +3.59% | 3.73% | 36 | +0.01241 | 62.52 |
| 合併，投影分路 | 1,775.4 | 15.72 | +1.10% | 0.30% | 0 | +0.02452 | 62.54 |
| 分路，末輪 | 1,763.7 | 15.83 |  | 0 | 0 | 0 | 62.43 |

兩輪分路合計 **1,756.1 輸入位置／秒**。完整合併 10 個計時步皆快於兩輪基準的同一步。首步共核對 72 個微批的路由遮罩及 136,916 個裁切前梯度抽樣值。完整合併的 36 個路由差異位置皆來自 oracle 微批，18 個進入深路徑、18 個離開。分投影臂的首步遮罩全數吻合，但兩個候選的期末抽樣權重均與基準不同。各臂的四個 rank 內部一致，兩次分路的逐步指標、留出評分及末步抽樣權重也一致。正式配方採分路 Tail，完整合併保留作為速度候選。[配對總表](../results/diamondhill-perf/rocm/qwen35-9b-dp4/runs/tail-oracle-split-summary.json) · [原始紀錄](../results/diamondhill-perf/rocm/qwen35-9b-dp4/runs/x/matched-global/)

## 數學序列的填充對齊

保持相同題目、監督位置與 FineWeb 資料，只把數學序列的右填充對齊從 64 改為 32 或 16。四個計時步的監督量均為 **74,045 token**。64／32／16 的總輸入位置為 **105,728／101,920／100,128**，步時分別為 **15.81／15.72／15.94 秒**。32 的整步收益約 **0.6%**，16 慢約 **0.8%**。兩種短對齊的首步梯度抽樣相對差分別為 **15.22%／9.63%**，留出交錯 CE 差為 **+0.00023／−0.00849 nats**。主比較沿用 64 對齊。[填充配對與數值紀錄](../results/diamondhill-perf/rocm/qwen35-9b-dp4/runs/w/matched-global/)

## 數學詞表權重梯度的副串流

9B 使用獨立的 `lm_head`。每個數學 `no_sync` 微批將詞表權重梯度送到副串流，保留原 BF16 加總順序，並在離開微批時寫回梯度桶。兩個 FineWeb 微批都沿用原版反向與同步。各 rank 執行 **402–444 次**延後的詞表權重梯度。首步梯度抽樣、五步訓練指標、期末抽樣權重與留出評分均一致。相同工作量下實測 **1,659 對 1,670 輸入位置／秒**，峰值保留 **61.93 對 61.88 GiB／GCD**，因此主配方沿用原本的梯度排程。[副串流配對](../results/diamondhill-perf/rocm/qwen35-9b-dp4/runs/v/matched-global/) · [本輪稽核總表](../results/diamondhill-perf/rocm/qwen35-9b-dp4/runs/tail-head-padding-summary.json)

## 稀疏 KL 梯度

沿用 BF16 詞表投影、FP32 Top-64 加尾桶的 KL、硬標籤 CE 及 KL 截零。稀疏路徑直接寫出 BF16 詞表梯度，逐列累加金標和 Top-64 的修正。在保留投影的數學微批，反向沿用已保留的 logits 和群組統計量。FineWeb 仍以 checkpoint 重算詞表投影，以控制峰值顯存。[接入程式](../results/diamondhill-perf/rocm/qwen35-9b-dp4/sft_probe.py) · [稀疏核心](../results/diamondhill-perf/qwen_sparse_kl_backward_probe.py)

HIP 0 上用 1、17、71、128 個位置及 248,320 詞表測前反向，涵蓋尾塊、金標在 Top-64 內外、近飽和尾桶與 KL 為零。CE、KL 和 **53,885,440 個 BF16 梯度值**逐位一致。128 個位置的損失反向中位數為 **1.62 → 0.22 ms**，計時範圍從詞表 logits 到其梯度。[檢查程式](../results/diamondhill-perf/rocm/qwen35-9b-dp4/verify_sparse_kl.py) · [算子讀數](../results/diamondhill-perf/rocm/qwen35-9b-dp4/runs/y/loss-preflight.json)

HIP 0–3 的四臂配對皆更新 9 步，取暖機後 7 步。每臂計時 194,752 個輸入位置及 137,914 個監督 token，首尾參考合計 **1,748.8 輸入位置／秒**。

| 稀疏 KL 範圍 | 輸入位置／秒 | 相對兩輪參考 | 峰值保留 GiB／GCD |
| --- | ---: | ---: | ---: |
| 原版，首輪 | 1,745.0 |  | 62.43 |
| 保留投影的數學微批 | 1,764.3 | +0.89% | 62.43 |
| 數學與 FineWeb 重播 | 1,755.3 | +0.37% | 62.08 |
| 原版，末輪 | 1,752.7 |  | 62.43 |

四臂的首步路由遮罩、136,916 個首步梯度抽樣值、逐步訓練指標、期末權重抽樣及留出評分均一致。各臂峰值實際配置均為 61.61 GiB／GCD。相對較快的末輪參考，數學版吞吐高 0.66%，含 FineWeb 版高 0.15%。兩種配置均可用探針的 `--arms` 重跑，分別指定 `gpu-tiled-save-math-projection-sparse-kl-math` 和 `gpu-tiled-save-math-projection-sparse-kl-all`。這輪以 9 步短測為驗證範圍。[配對總表](../results/diamondhill-perf/rocm/qwen35-9b-dp4/runs/sparse-kl-summary.json) · [原始紀錄](../results/diamondhill-perf/rocm/qwen35-9b-dp4/runs/y/matched-global/)

## 硬標籤交叉熵的重算

保留原 FP32 log-softmax、硬標籤 CE 和 Top-64 教師目標的前向。反向用原 BF16 logits、每列最大值及 FP32 對數歸一化項直接寫出 BF16 梯度。數學微批沿用已保留的 BF16 投影，FineWeb 只重做線性投影。候選涵蓋深路徑和純 CE 的交錯路徑。[候選實作](../results/diamondhill-perf/rocm/qwen35-9b-dp4/hard_ce_probe.py)

在 HIP 0、248,320 詞表、128 個監督位置，從 logits 到其梯度的前反向由 **2.154 降至 1.052 ms**，此區段的峰值額外配置由 **365 降至 244 MiB**。補齊 1／17／71／128 列的正常和壓力測例後，107,770,880 個 BF16 梯度值的數值一致，位元差異皆為帶符號零。17／71／128 列的完整詞表投影另外核對硬標籤 CE、Top-64 目標、輸入和投影權重梯度，皆逐位元一致。[單 GCD 預檢](../results/diamondhill-perf/rocm/qwen35-9b-dp4/runs/af/compact-ce-summary.json)

HIP 0–3 整步對照依序跑基準、候選、基準。各臂取 8 步中的後 6 步，計時涵蓋 **166,656 個輸入位置和 118,001 個監督 token**。三臂吞吐為 **1,852.25／1,859.86／1,852.32 輸入位置／秒**，候選增加 0.41%。峰值保留為 **62.05／62.17／62.05 GiB／GCD**。

兩支基準逐步指標、留出集、完整模型及四份 AdamW 狀態均一致。候選首步路由遮罩一致，裁切前梯度抽樣相對 L2 差 **0.41%**，後續交錯 CE 最大差 **0.00847 nats**，期末模型和優化器雜湊也已分岔。兩塊、三路詞表的獨立重播則保留原梯度加總順序，完整權重及輸入梯度一致。正式入口維持原本的 CE。[整步配對與加總順序讀數](../results/diamondhill-perf/rocm/qwen35-9b-dp4/runs/af/compact-ce-summary.json)

同一配方另跑一次真實首步，在每個硬 CE 分塊用相同 logits、標籤和上游梯度比對 PyTorch。四個 rank 的數學與 FineWeb 各查 128 塊，合計在 7,286,702,080 個座標中找到 **3,007 個非零數值差異**。差異出現在詞表投影的反向矩陣乘法與 DDP 歸約之前，合成預檢沒有覆蓋到這些實際輸入。[首步逐分塊核對](../results/diamondhill-perf/rocm/qwen35-9b-dp4/runs/af/shadow/)

### 正解梯度的融合乘加

在同一批真實輸入上，重建的 FP32 log-softmax 與原算子逐位元一致。把重建值交給 PyTorch 的反向也得到完全相同的 BF16 梯度。原先的 3,007 處梯度差異全在正解詞元，改以單次 FP32 捨入計算乘加即可在這些座標還原原梯度。[分塊定位紀錄](../results/diamondhill-perf/rocm/qwen35-9b-dp4/runs/ag/reconstruction-summary.json)

修正版只在正解位置執行融合乘加。單 GCD 補測高信心、正解兩項相消的情形。128 個監督位置的純 CE 前反向由 **2.109 降至 1.041 ms**，三種分塊連同完整詞表投影再度通過輸入與權重梯度的逐位元核對。[邊界測例與算子讀數](../results/diamondhill-perf/rocm/qwen35-9b-dp4/runs/ag/gold-fma-head.json)

修正版用真實首步的數學與 FineWeb 投影重做逐分塊比對，**7,286,702,080 個 BF16 梯度全數逐位元一致**。HIP 0–3 再依序跑基準、修正版、基準，各更新 7 步。三臂的逐步指標、首步梯度抽樣、路由遮罩、留出集、完整模型與四份 AdamW 狀態均一致。[首步分塊稽核](../results/diamondhill-perf/rocm/qwen35-9b-dp4/runs/ag/exact-shadow-audit.json) · [完整配對](../results/diamondhill-perf/rocm/qwen35-9b-dp4/runs/ag/gold-fma-summary.json)

排除兩步暖機後，各臂計時 **138,112 個輸入位置和 98,161 個監督 token**。吞吐依序為 **1,845.96／1,848.48／1,834.12 輸入位置／秒**，修正版相對兩支基準合計快 **0.46%**，相對較快的一支快 **0.14%**，峰值保留顯存多 **0.12 GiB／GCD**。修正版保留在調優入口，可用 `--arms` 選取 `gpu-tiled-save-math-projection-pipeline-compact-ce-gold-fma`。[原始紀錄](../results/diamondhill-perf/rocm/qwen35-9b-dp4/runs/ag/exact-paired/)

## 依實際更新選取 GEMM 形狀

在 HIP 0–3 跑實際 9B 更新，第 3 步記錄每個 BF16 `mm` 的形狀、步幅、次數及 GPU event 時間。四個 rank 共取得 1,282 個可重播形狀，前 96 個占所記錄 GEMM 聚合時間的 74.0%。按聚合時間排序後分給四個 GCD 重搜，以現用 25 項表作為參考。通過兩組輸入逐位元比對且縮短算子時間的 57 個解法中，49 個新增、8 個替換，合成 74 項表。128 位置詞表前向為 **2.76 → 2.61 ms**。追蹤只用來選取形狀，整步計時關閉追蹤。[形狀與調優結果](../results/diamondhill-perf/rocm/qwen35-9b-dp4/runs/z/measured-scan-retry/) · [GEMM 表](../results/diamondhill-perf/rocm/qwen35-9b-dp4/runs/z/measured-scan-retry/tuned.csv) · [掃描程式](../results/diamondhill-perf/rocm/qwen35-9b-dp4/scan_gemm.py)

三臂依序測原表、74 項表、原表。每臂取 9 步中的後 7 步，均處理 194,752 個輸入位置及 137,914 個監督 token。吞吐依序為 **1,755.7／1,760.5／1,760.5 輸入位置／秒**，候選比兩輪基準合計高 0.14%，與末輪原表相同到小數點後一位。三臂的首步梯度抽樣、72 個路由遮罩、逐步指標、期末權重抽樣與留出評分一致，峰值保留皆為 62.43 GiB／GCD。以 25 項表作為主配方，74 項表可用探針的 `--traced-gemm-table` 重跑。[配對總表](../results/diamondhill-perf/rocm/qwen35-9b-dp4/runs/traced-gemm-summary.json) · [原始紀錄](../results/diamondhill-perf/rocm/qwen35-9b-dp4/runs/z/matched-global/)

## 正式 SFT 與接續

在 DiamondHill 的程式目錄使用 `qwen_native_skip_sft.py launch --rocm --devices 0 1 2 3`。`--pipelined-adamw-gib 9` 啟用雙緩衝 FP32 AdamW。`--retain-grad-buckets` 會在載入或配置 AdamW 狀態前建立 DDP 梯度桶。搭配 `--retain-math-vocab-projection` 時，最多 512 個監督位置的數學微批會保留 BF16 詞表投影。Qwen3.5-9B 的訓練、留出評估與存檔使用模型自帶的獨立詞表頭。[訓練入口](../qwen_native_skip_sft.py) · [優化器實作](../qwen_tiled_adamw.py)

在 ROCm 多 rank 的 BF16 ZeRO 入口加上 `--zero-allgather`，各 rank 以完整範數裁切自己要更新的梯度。相差至多一個元素的權重分片走一次原地 all-gather，其餘分片走原本的廣播。實際同步方式記在 `design.json` 的 `zero_parameter_sync`。兩種方式共用同一個訓練簽名與復原格式。[正式 ZeRO 實作](../qwen_zero.py)

HIP 0–3 已驗證雙向接續。從廣播版保存的第 3 步切換到 all-gather，以及從 all-gather 保存的第 3 步切回廣播，均完成第 4–5 步。兩個方向的訓練指標、留出評估與 431 個期末權重張量均與原對照一致。載入第 3 步復原檔後，模型、四份 FP32 AdamW 狀態、PyTorch RNG 與路由採樣 RNG 都逐項一致。兩次獨立啟動的 Python 全域 RNG 不同，原始檔案的 SHA-256 各自記在復原索引。這次正式入口驗證涵蓋五步，吞吐數字沿用上面的七步配對。[廣播切到 all-gather](../results/diamondhill-perf/rocm/qwen35-9b-dp4/runs/ai/old-to-new.verify.json) · [all-gather 切回廣播](../results/diamondhill-perf/rocm/qwen35-9b-dp4/runs/ai/new-to-old.verify.json) · [重跑腳本](../results/diamondhill-perf/rocm/qwen35-9b-dp4/runs/ai/run-production.sh)

以下指令使用探針的預處理資料，先在第 3 步保存並退出，再從第 4 步接續。正式資料可透過 `--data` 指定。`--out` 放在 `/media/P4501`，復原點輪替時會同時保留新舊兩代，另需留出最終權重的空間。

```bash
base=/media/PM4500/skipllm/results/qwen35-9b-native-probe-20261206
out=$(mktemp -d /media/P4501/skipllm-runs/qwen35-9b-sft.XXXXXX)
python_bin=/home/pc/anaconda3/envs/gemma4-cpu/bin/python
export PYTHONPATH="${PWD}:$base/code:/media/PM4500/skipllm/qwen35-reader-pilot/deps/fla-0.6.0"
sft_args=(launch --rocm --devices 0 1 2 3 --mode dyn20_32
  --model /media/PM4500/skipllm/models/Qwen3.5-9B --data "$base/tokenized" --out "$out"
  --epochs 1 --max-steps 5 --resume-every 3 --context 1024
  --batch-math 1 --math-micro-per-step 16 --batch-fineweb 1 --replay-micro-per-step 2
  --bf16-zero --pipelined-adamw-gib 9 --retain-grad-buckets --fla-conv-backward
  --retain-math-vocab-projection --precompute-token-indices --precompute-batch-counts
  --layer-checkpoint-threshold 1024 --chunk 128 --reuse-oracle-kl --router-mask-warmup 0
  --inter-kl-weight 0.2 --lr 1.5e-5 --lr-min 1.5e-6 --warmup-steps 2 --seed 3417
  --eval-batch 1 --eval-every 100 --log-every 1 --archive-steps
  --gemm-table "$base/dp4-sft-gemm-20261206i/scan/tuned.csv")
"$python_bin" qwen_native_skip_sft.py "${sft_args[@]}" --stop-after-step 3
"$python_bin" qwen_native_skip_sft.py "${sft_args[@]}"
```

這組指令在 HIP 0–3 實際從第 3 步保存並退出，重啟後接第 4–5 步。與不中斷的 5 步對照相比，逐步訓練指標、33,123 個數學監督位置的留出評估，以及完整 17.92 GB 模型權重的 SHA-256 均一致。正式評估載入器讀回的 431 個權重張量也通過同一份雜湊核對。接續時已校驗復原點的模型檔與四個 FP32 優化器分片。

原版保存流程的復原點合計 **125.47 GB**。從第 3 步指標落盤到 P4501 上的復原索引發布約 **470 秒**，包含暫存、複製與讀回校驗。[接續驗證](../results/diamondhill-perf/rocm/qwen35-9b-dp4/runs/ac/resume-verification.json) · [保存耗時](../results/diamondhill-perf/rocm/qwen35-9b-dp4/runs/ac/checkpoint-timing.json) · [實際啟動參數](../results/diamondhill-perf/rocm/qwen35-9b-dp4/runs/ac/launch-script.log)

### 全參長訓的復原間隔

DiamondHill 新開的 9B 全參長訓建議明確傳入 `--resume-every 400`。這個選項控制含優化器、隨機狀態與模型的滾動復原點。`--eval-every` 及 `--archive-steps` 仍按實驗設計設定。3,990 步的兩輪實驗可保留第 1,995 步和終點 BF16 權重供評測。這兩份評測權重不足以恢復優化器。

以 2026-12-19 的 SciMCQ 同資料流對照為例，從兩個 `train.log` 的 `checkpoint_save_seconds` 取中位數。Static24 取前 12 次，Native32 取前 11 次。兩者實跑間隔均為 200 步。以中位數線性外推，3,990 步改為每 400 步保存，完整復原點從 19 次減到 9 次。

| DP4 臂 | 單次大小 | 單次耗時中位數 | 每臂預估節省 |
|---|---:|---:|---:|
| Static24 | 94.19 GiB | 244.7 秒 | 40.8 分鐘 |
| Native32 | 116.74 GiB | 302.0 秒 | 50.3 分鐘 |

兩臂平行時，整體時間取決於較晚完成的臂，兩組的節省量不能相加。估算假設同步寫入、儲存負載相近且沒有中斷。若中斷時機均勻分布，平均要重跑的步數約從 100 增至 200。若恰在新復原點發布前失敗，可能要回退整個間隔。頻繁中斷或短探針可縮短間隔。存檔間隔參與恢復簽章，既有作業及其續跑保留原設定。

### 復原點直接寫入與平行校驗

模型及優化器分片依序寫入輸出磁碟的 `.incoming` 目錄，序列化時同步計算 SHA-256。各 rank 在檔案同步後平行讀回校驗。全數通過才將目錄改名並發布 `latest.json`，索引落盤後再清理舊世代。兩 rank 的故障注入測試驗證了讀回損毀時保留舊索引、重試成功後輪替，以及載入與恢復 RNG 的行為。[保存實作](../qwen_sft_resume.py)

同一份 9B DP4 配方在 P4501 寫入 **125.47 GB** 復原點，從第 3 步指標落盤到索引發布由 **470.11 秒降至 318.86 秒**，每次少 151.25 秒（32.2%）。新流程的序列化、寫入與同步占 286.00 秒，平行讀回校驗占 32.86 秒。[原流程耗時](../results/diamondhill-perf/rocm/qwen35-9b-dp4/runs/ac/checkpoint-timing.json) · [直接寫入耗時](../results/diamondhill-perf/rocm/qwen35-9b-dp4/runs/ad/checkpoint-timing.json)

正式入口從新流程保存的第 3 步復原點繼續跑到第 5 步。與不中斷的對照相比，五步訓練指標、完整留出評估及最終模型的 431 個權重張量均完全一致。已發布的五個檔案也與讀回校驗的檔案清單、大小及雜湊一致。[驗證紀錄](../results/diamondhill-perf/rocm/qwen35-9b-dp4/runs/ad/direct-save-verification.json)

寫入器對至少 1 MiB 的儲存區同時執行檔案寫入與 SHA-256。兩項操作都完成後才交回 PyTorch 的序列化回呼。正式寫入器在 DiamondHill P4501 用 1 GiB CPU 測例做四次反序配對，含 `fsync` 的寫入中位數為 **2.36 → 2.06 秒（少 12.7%）**，兩版檔案的位元組數和 SHA-256 一致。兩個 Gloo CPU rank 的故障注入確認損毀時舊索引仍可用，重試可發布並復原模型、優化器、CPU RNG 與模擬的裝置 RNG。[P4501 寫入配對](../results/diamondhill-perf/rocm/qwen35-9b-dp4/runs/bo/production/production-p4501.json) · [兩 rank 復原驗證](../results/diamondhill-perf/rocm/qwen35-9b-dp4/runs/bo/production/gloo-recovery.log)

9B 4,096 DP4 的第 3 步使用同一份訓練狀態，先寫重疊版，再寫循序版。兩份 **125.47 GB** 復原點的五個檔案大小與 SHA-256 全部一致。從開始保存到索引發布，由循序版 **323.40 秒**降至重疊版 **315.74 秒（少 7.66 秒，2.37%）**。其中序列化與寫入為 **290.24 → 281.88 秒**，讀回校驗為 **33.16 → 33.85 秒**。兩個數字取自一次同輪配對。從重疊版接續到第 5 步後，逐步指標、留出評估、431 個模型張量與四份完整 AdamW 分片均和不中斷的對照逐位元一致。[完整復原點配對](../results/diamondhill-perf/rocm/qwen35-9b-dp4/runs/bp/summary.json) · [重跑腳本](../results/diamondhill-perf/rocm/qwen35-9b-dp4/runs/bp/run_recovery_pair.sh)

## 2048 上下文壓測

HIP 0–3 的 `dyn20_32` 沿用 BF16 ZeRO、`--zero-allgather`、`--pipelined-adamw-gib 9`、詞表分塊 `--chunk 128` 與每卡一列的數學和重播微批。將 `--context` 設為 2048，並保留 `--layer-checkpoint-threshold 1024`，讓超過 1024 的序列在訓練時重算層內活化。重播資料的 manifest 必須記錄 `context: 2048` 與 `row_width: 2049`，供輸入和右移標籤使用。現有 1024 設定的 CE 欄位名稱保留，2048 使用 `fineweb_2048_ce`。[訓練入口](../qwen_native_skip_sft.py) · [重跑腳本](../results/diamondhill-perf/rocm/qwen35-9b-dp4/runs/aj/run_context.sh)

1024 與 2048 的重播對照使用同一批 FineWeb 文件的連續前綴，並維持相同數學樣本、每步 64 題及 8 列重播。另一臂在數學提示或答案中插入文字，讓 128 個數學樣本實際達到 2048，最長答案有 1989 個監督位置。插入組用於驗證形狀與顯存，正式資料效益需另以原始長題評估。[資料樣本](../results/diamondhill-perf/rocm/qwen35-9b-dp4/runs/aj/replay-sample.json) · [數學形狀](../results/diamondhill-perf/rocm/qwen35-9b-dp4/runs/aj/math-shape-plan.json)

| 場景 | 秒／步 | 輸入位置／秒 | 最高配置 GiB／GCD | 最高保留 GiB／GCD |
| --- | ---: | ---: | ---: | ---: |
| 短數學，1024 重播 | 14.83 | 1,729 | 61.80 | 62.05 |
| 短數學，2048 重播 | 18.28 | 1,851 | 59.53 | 60.01 |
| 混合長數學，2048 重播 | 40.19 | 2,283 | 58.20 | 58.53 |

各組完成四次更新，取暖機後三步計時，皆未遇到 OOM。相同短數學批次下，每步重播從 8192 增至 16,384 tokens，步時多 23.3%，輸入位置吞吐高 7.0%。2048 的保留顯存較低，因為 2048 重播觸發了層內重算。混合長數學組的步時反映更多實際輸入位置。[測試總表](../results/diamondhill-perf/rocm/qwen35-9b-dp4/runs/aj/summary.json)

使用 9B tokenizer 重算這批 89,562 題的全部 156,805 條數學軌跡，最長訓練輸入是 980 tokens，超過 1024 的軌跡為零。因此現有資料升到 2048 時，增加的是重播的上下文。若要訓練更長的數學答案，需先取得長軌跡，再用 `prepare-data --context 2048` 建立對應資料。[完整長度稽核](../results/diamondhill-perf/rocm/qwen35-9b-dp4/runs/aj/registered-lengths.json) · [資料入口](../qwen_math_cot_sft.py)

正式入口的選用旗標 `--checkpoint-interleaved-by-width` 以交錯中段 gather 後的實際寬度套用重算門檻。Writer、全深中段及 Tail 仍按原序列長度判斷。短數學加 2048 重播的正式入口複驗為 **1851 → 1876 輸入位置／秒（+1.36%）**，長數學壓測中的獨立對照為 **2283 → 2368（+3.75%）**。兩組配對的逐步指標、留出評估及期末權重抽樣一致。最高配置顯存相同，長數學組的保留顯存增加 0.10 GiB／GCD。[兩組配對與入口複驗](../results/diamondhill-perf/rocm/qwen35-9b-dp4/runs/aj/summary.json)

## 4096 上下文壓測

在同一組 HIP 0–3 上沿用每卡一列的微批、9 GiB GPU AdamW 狀態預算及 `--chunk 128`。設定 `--context 4096 --layer-checkpoint-threshold 1024`，使用每列 4097 個詞元的重播資料。4096 重播每步共 32,768 個監督位置。這組重播從能提供完整 4096-token 前綴的 FineWeb 文件抽樣。數學壓測另外構造 32 個長提示和 32 個長答案，實際輸入長度皆為 4096，單份答案最多 4037 個監督位置。[重播樣本](../results/diamondhill-perf/rocm/qwen35-9b-dp4/runs/ak/replay-sample.json) · [數學形狀](../results/diamondhill-perf/rocm/qwen35-9b-dp4/runs/ak/math-shape-plan.json) · [重跑腳本](../results/diamondhill-perf/rocm/qwen35-9b-dp4/runs/ak/run_4096.sh)

| 場景 | 秒／步 | 輸入位置／秒 | 最高配置 GiB／GCD | 最高保留 GiB／GCD |
| --- | ---: | ---: | ---: | ---: |
| 短數學，4096 重播 | 23.80 | 2,110 | 59.53 | 60.03 |
| 混合長數學，4096 重播 | 48.17 | 2,338 | 58.17 | 58.63 |

兩組各完成四步更新及留出評估，取暖機後三步計時。9 GiB 常駐配置皆未遇 OOM。這次測的是 4096 的訓練顯存與吞吐，長數學組的插入文字用於壓測。[驗證總表](../results/diamondhill-perf/rocm/qwen35-9b-dp4/runs/ak/summary.json)

目前的 4096 短測配方使用 `--retain-replay-vocab-rows 4096 --fused-replay-vocab-gradient --paired-replay-vocab-gradient --paired-replay-vocab-input-gradient`。保持每 GCD 每微批一列，並為 FineWeb 重播準備 `context` 為 4096、`row_width` 為 4097 的資料。最新版吞吐與長數學顯存見[成對計算詞表輸入梯度](#成對計算詞表輸入梯度)。

### 交錯中段的重算門檻

`--checkpoint-interleaved-threshold 1536` 依照 gather 後的寬度決定交錯中段是否重算。`--layer-checkpoint-threshold 1024` 用於其他路徑。4096 重播在這份資料上的 gather 寬度為 1318，計時區間共 24 次呼叫，涵蓋四個 rank。

短數學加 4096 重播的三次配對依序為原設定、1536、原設定。三個計時步合計分別為 **71.01／71.02／71.14 秒**，四步的指標、留出評估與完整模型權重雜湊吻合。此批次沿用原設定。

混合長數學與 4096 重播使用同一份壓測資料，比較先前的原設定和 1536 門檻。三步合計 **144.52 → 141.39 秒**，輸入吞吐 **+2.21%**。四個 rank 合計減少 48 次交錯中段重算，26 次寬度較大的呼叫仍重算。最高保留顯存為 **58.63 → 58.60 GiB／GCD**，四步的指標、留出評估及權重抽樣吻合。[門檻實作](../qwen_native_skip.py) · [配對紀錄](../results/diamondhill-perf/rocm/qwen35-9b-dp4/runs/al/summary.json)

### 重播詞表投影快取

`--retain-replay-vocab-rows 2048` 在每個重播微批的各條詞表投影路徑保留最多 2048 個位置的 BF16 logits，以完整分塊為單位。反向可直接使用這些 logits 計算損失，省下對應的投影矩陣乘法。測試設定為 4096 重播、`--chunk 128` 及每卡每微批一列。[訓練入口](../qwen_native_skip_sft.py) · [分塊邊界測試](../results/diamondhill-perf/rocm/qwen35-9b-dp4/runs/am/boundary.json)

短數學加 4096 重播的正式入口複驗在三個計時步處理 150,656 個輸入位置，三步合計 **70.23 秒**，相對兩輪基準平均 **71.07 秒**，吞吐增加 **1.21%**，達 **2145 輸入位置／秒**。逐步指標、留出評估與完整 17.92 GB BF16 權重雜湊吻合。最高保留顯存為 **60.03 GiB／GCD**。探針版也通過相同的數值核對，量到 **+1.82%**。[配對結果與正式入口複驗](../results/diamondhill-perf/rocm/qwen35-9b-dp4/runs/am/summary.json)

把短數學加 4096 重播的快取測試延長到六步，依序使用 `--retain-replay-vocab-rows` **2048、4096、2048**，取每輪後四步計時。合計步時分別為 **95.14、93.88、94.78 秒**，全量快取達 **2221 輸入位置／秒**，比兩輪基準平均快 **1.15%**，比最快基準快 **0.96%**。三輪六步指標、留出評估及完整 BF16 權重雜湊一致。重播前向結束時的配置量從 **47.75 增至 50.59 GiB／GCD**，三輪整步最高保留量均為 **60.11 GiB／GCD**。此批型可使用 `--retain-replay-vocab-rows 4096`。[六步配對](../results/diamondhill-perf/rocm/qwen35-9b-dp4/runs/an/summary.json) · [重跑腳本](../results/diamondhill-perf/rocm/qwen35-9b-dp4/runs/an/run_full_cache.sh)

### 重播 Writer 活化保留

在短數學加 4096 重播的同一批型上，保留 Writer 末四層的活化值測得 **2221 輸入位置／秒**，與前後基準相當。峰值保留顯存由 **60.11 增至 61.29 GiB／GCD**。全量詞表快取搭配末八層保留時，第二步重播反向在請求 **1.89 GiB** 顯存時遇到 OOM。把詞表快取減至 2048 後，末八層保留組完成六步，峰值保留顯存為 **62.75 GiB／GCD**，吞吐比原全量詞表快取配置低 **13.1%**。兩個完成的候選都通過逐步指標、留出評估與完整 BF16 權重雜湊核對。Writer 保留方案以實驗補丁封存。[四層及 OOM 紀錄](../results/diamondhill-perf/rocm/qwen35-9b-dp4/runs/ao/summary.json) · [八層加半量快取](../results/diamondhill-perf/rocm/qwen35-9b-dp4/runs/ap/summary.json) · [實驗補丁](../results/diamondhill-perf/rocm/qwen35-9b-dp4/runs/ao/writer-retention.patch)

### AdamW 常駐預算

短數學加 4096 重播使用全量詞表快取時，將 `--pipelined-adamw-gib` 從 9 調至 11，六步跑完且通過逐步指標、留出評估與完整 BF16 權重雜湊核對。兩輪 9 GiB 基準的四個計時步合計 **93.88／93.86 秒**，11 GiB 為 **92.89 秒**，達 **2245 輸入位置／秒（+1.05%）**。最高保留顯存從 **60.11 升至 62.10 GiB／GCD**。一般長跑使用 9 GiB，11 GiB 的數據限於這組短數學與固定 4096 重播微批。[AdamW 配對結果](../results/diamondhill-perf/rocm/qwen35-9b-dp4/runs/aq/summary.json)

### 4096 重播的詞表損失反向

在獨立的訓練程式副本接入既有融合硬標籤 CE 與稀疏 Top-64 KL，使用全量重播投影快取和 9 GiB AdamW 常駐預算。深路徑和交錯路徑保留 BF16 logits 及逐列 CE 統計量，短路徑保留分組機率供反向使用。三臂依序為原版、候選、原版，各跑六步，後四步均處理 **208,512 個輸入位置、176,667 個監督 token**。逐步訓練指標、留出評估及完整 BF16 權重雜湊一致。[接入與計時程式](../results/diamondhill-perf/rocm/qwen35-9b-dp4/runs/ar/instrument_long_replay.py) · [配對總表](../results/diamondhill-perf/rocm/qwen35-9b-dp4/runs/ar/summary.json)

以各 rank、各計時步的 GPU event 中位數計算，兩個重播微批的反向合計由 **8.99 降至 8.67 秒／步**，數學前反向約 **9.9 秒／步**。整步吞吐為 **2225.5／2256.0／2237.4 輸入位置／秒**，候選比兩輪原版合計快 **1.10%**，比最快原版快 **0.83%**。三臂峰值保留顯存均為 **60.11 GiB／GCD**。此結果涵蓋短數學加固定 4096 重播，候選保留於短測入口。[執行腳本](../results/diamondhill-perf/rocm/qwen35-9b-dp4/runs/ar/run_long_replay.sh) · [環境與檔案雜湊](../results/diamondhill-perf/rocm/qwen35-9b-dp4/runs/ar/runtime.json)

### 4096 重播的 GEMM 補掃

沿用融合詞表損失，在暖機後一個完整更新追蹤兩個 4096 重播微批。四個 rank 的 GPU event 中位數為 GEMM 前向 **1.83 秒**、反向 **5.60 秒**。hipBLASLt 掃描涵蓋 41 個符合矩陣布局條件的形狀，21 個新增解法在兩組輸入上逐位元一致且比原解法快。按追蹤呼叫次數外推，每 rank 的 GEMM 約省 **110 ms／步**，此值來自單算子測量。[原始追蹤](../results/diamondhill-perf/rocm/qwen35-9b-dp4/runs/as/replay-trace/) · [合併後 46 項表](../results/diamondhill-perf/rocm/qwen35-9b-dp4/runs/as/scan/tuned.csv)

整步配對各跑六步，後四步均處理 **208,512 輸入位置**。46 項表與同輪 25 項表分別測得 **2270.9／2273.3 輸入位置／秒**，重播反向中位數為 **8.75／8.68 秒／步**；兩臂最高保留顯存均為 **60.11 GiB／GCD**，逐步指標、留出評估及完整 BF16 模型雜湊一致。先前同一 25 項表為 2256.0 位置／秒，約 0.8% 的跨輪差高於這次候選與同輪對照的差距。此批型採 25 項表。[配對總表](../results/diamondhill-perf/rocm/qwen35-9b-dp4/runs/as/summary.json) · [掃描與重跑入口](../results/diamondhill-perf/rocm/qwen35-9b-dp4/runs/as/run_tune.sh)

### 4096 重播的兩層 checkpoint

在需重算且長度至少 4096 的路徑，將相鄰層綁成兩層一個非重入 checkpoint。短數學和重播中 gather 後的 1318 位置交錯中段沿用原重算配方。四個 rank 的 **32 次**配對取樣中，重播前向結束時每次少配置 **0.625 GiB**，兩臂整步峰值配置／保留皆為 **59.58／60.11 GiB／GCD**。CPU 測例涵蓋 dropout、末尾短分組、輸入與參數梯度及 RNG 恢復。[CPU 核對](../results/diamondhill-perf/rocm/qwen35-9b-dp4/runs/at/cpu-parity.json) · [分組實作](../results/diamondhill-perf/rocm/qwen35-9b-dp4/runs/at/grouped_checkpoint.py)

在融合詞表損失、25 項 GEMM 表及 9 GiB AdamW 預算下，兩層組與同輪單層組分別測得 **2265.2／2276.5 輸入位置／秒**。兩個重播微批的反向中位數合計由 **8.67 增至 8.82 秒／步**。兩臂的六步訓練指標、留出評估及完整 BF16 權重雜湊一致。此批型採單層 checkpoint。[實機配對](../results/diamondhill-perf/rocm/qwen35-9b-dp4/runs/at/summary.json) · [重跑入口](../results/diamondhill-perf/rocm/qwen35-9b-dp4/runs/at/run_groups.sh)

### 4096 重播的詞表權重梯度累加

9B 詞表梯度每個分塊乘上 128 個位置，產出 `248320 × 4096` 的 BF16 權重梯度。融合核心先把 FP32 矩陣乘積捨入成 BF16，再按原分塊順序加進 BF16 目的緩衝。32 組配置在相同輸入上逐位元通過 **1,017,118,720 個梯度值**比對。最快的 `128 × 256 × 32` tile 以八個 wave64 執行，未出現寄存器溢出，同 GCD 的單分塊時間由 **9.28 降至 5.80 ms**。[融合核心與掃描](../results/diamondhill-perf/rocm/qwen35-9b-dp4/runs/au/vocab_accumulate.py) · [算子配對](../results/diamondhill-perf/rocm/qwen35-9b-dp4/runs/au/summary.json)

融合版本將每個重播微批的完整詞表梯度交回既有參數的 autograd 邊，由 DDP 和 ZeRO 處理梯度同步及更新。各 rank 每步驗證 **190 次融合累加**，兩個重播微批的反向中位數從 **8.67 降至 8.27 秒／步**。整步吞吐由 **2265.8 升至 2302.4 輸入位置／秒（+1.62%）**，最高保留顯存同為 **60.11 GiB／GCD**。兩臂各跑六步，逐步指標、留出評估及完整 BF16 權重雜湊吻合。此候選在全量詞表快取、融合詞表損失及短數學加固定 4096 重播上經過驗證，已接入短測入口。[整步配對](../results/diamondhill-perf/rocm/qwen35-9b-dp4/runs/au/summary.json) · [重跑入口](../results/diamondhill-perf/rocm/qwen35-9b-dp4/runs/au/run_ordered_replay.sh)

正式 SFT 入口可加上 `--fused-replay-vocab-gradient`。適用於 gfx90a 的 Qwen3.5-9B `dyn20_32`、BF16 ZeRO、`--context 4096 --batch-fineweb 1 --chunk 128 --retain-replay-vocab-rows 4096`。旗標在路由暖機結束後用於重播，數學微批和留出評估沿用原投影。正式入口保留原 CE／KL，兩臂各更新六步，後四步的吞吐為 **2246.0 → 2284.8 輸入位置／秒（+1.72%）**，重播反向中位數為 **8.98 → 8.49 秒／步**。最高保留顯存皆為 **60.11 GiB／GCD**。逐步指標、留出評估及完整 BF16 模型雜湊一致，四張 GCD 的計數都確認從第二步起每步融合 190 次。[正式入口](../qwen_native_skip_sft.py) · [正式入口配對](../results/diamondhill-perf/rocm/qwen35-9b-dp4/runs/av/summary.json)

### 4096 重播的 SwiGLU 融合

融合 SiLU 與逐元素乘法，保留 BF16 SiLU 輸出及反向中間 cotangent 的捨入。`4096 × 12288` 前反向由 **1.18 降至 0.71 ms**，`1318 × 12288` 由 **0.396 降至 0.282 ms**。兩種形狀以及涵蓋 65,280 種有限 BF16 gate 編碼的測例，輸出、gate 梯度與 up 梯度均逐位元相同。整步候選只融合序列長度至少 1024 的 FFN，每 rank 每步在 4096／1318 位置各呼叫 **160／48 次**，計數包含重算。[算子與配對資料](../results/diamondhill-perf/rocm/qwen35-9b-dp4/runs/aw/summary.json)

沿用正式詞表梯度融合及原 25 項 GEMM 表，六步配對的訓練指標、留出評估及完整 BF16 權重雜湊一致。單步重播反向中位數約少 **44 ms**，整步吞吐為 **2290.1 → 2292.8 位置／秒（+0.12%）**。峰值保留顯存約 **60.11／60.13 GiB／GCD**，前輪相同原版配方為 2284.8 位置／秒。SwiGLU 融合保留在短測入口，正式配方採原 SwiGLU。[短測入口](../results/diamondhill-perf/rocm/qwen35-9b-dp4/runs/aw/run_training.sh) · [融合核心](../results/diamondhill-perf/rocm/qwen35-9b-dp4/runs/aw/eager_swiglu.py)

### 4096 重播的 RMSNorm 融合

保留 Qwen 的 FP32 均方和梯度歸約，融合縮放、轉型及輸入梯度的逐元素運算。`4096 × 4096` 的前反向由 **2.04 降至 0.86 ms**，`1318 × 4096` 由 **0.74 降至 0.56 ms**。兩種形狀與極端列尺度及接近 `−1` 權重的測例，輸出、輸入梯度和權重梯度均逐位元一致。訓練只在長度至少 1024 的單列 BF16 decoder 正規化啟用，每 rank 每步共 **422 次**，包含重算。[算子與整步配對](../results/diamondhill-perf/rocm/qwen35-9b-dp4/runs/ax/summary.json) · [核心實作](../results/diamondhill-perf/rocm/qwen35-9b-dp4/runs/ax/eager_rms.py)

沿用正式詞表梯度融合，同輪六步配對的重播前反向合計少 **0.26 秒／步**，重播前向結束時少配置 **0.281 GiB／GCD**。整步吞吐為 **2278.9 → 2292.1 位置／秒（+0.58%）**，前輪相同原版配方為 2290.1 位置／秒。峰值保留顯存兩臂均為 **60.11 GiB／GCD**，逐步指標、留出評估及完整 BF16 權重雜湊一致。候選保留在短測入口。[執行腳本](../results/diamondhill-perf/rocm/qwen35-9b-dp4/runs/ax/run_training.sh)

### 等長數學微批的 Writer 配對

在同一更新內用 `--pair-equal-writer` 合併四個 rank 同時等長的兩個數學微批。每個線性投影仍以原微批形狀執行，兩個 Reader 各自算 loss，再將上游梯度交回合併的 Writer。四個計時步共有 20 對，Writer 呼叫每 rank 從 **64 降至 44 次**，兩臂處理相同的 **208,512 輸入位置及 176,667 監督 token**。[排程稽核](../results/diamondhill-perf/rocm/qwen35-9b-dp4/runs/ay/schedule.json) · [重跑入口](../results/diamondhill-perf/rocm/qwen35-9b-dp4/runs/ay/run_math_pairs.sh)

同輪六步配對的數學階段中位數由 **9.96 降至 9.86 秒／步**，整步吞吐由 **2291.5 升至 2302.7 位置／秒（+0.49%）**。峰值保留顯存由 **60.11 升至 60.62 GiB／GCD**。期末完整 BF16 權重雜湊不同，留出集深／交錯／短路徑 CE 差為 **+0.001573／−0.001668／+0.004393 nats**。這是六步的數值配對，此批型採獨立的 Writer 微批。[配對與數值差](../results/diamondhill-perf/rocm/qwen35-9b-dp4/runs/ay/summary.json)

### 4096 配方的數學詞表梯度累加

依照原數學微批與梯度累加順序，逐一比對實際排程的 **118 種**詞表分塊長度。**87 種**逐位元一致且較快，其餘 31 種走原 GEMM 加法。128 位置的完整分塊從 **9.23 降至 5.83 ms**，四個 rank 在第 2–6 步共呼叫 **655 次**融合累加，其中 278 次為變長尾塊。[算子與排程稽核](../results/diamondhill-perf/rocm/qwen35-9b-dp4/runs/az/summary.json)

同輪 DP4 六步配對中，數學階段中位數從 **9.96 降至 9.88 秒／步**，整步吞吐為 **2292.0 → 2287.2 輸入位置／秒（−0.21%）**。兩臂最高保留顯存都是 **60.11 GiB／GCD**，逐步指標、留出評估與完整 BF16 權重雜湊一致。數學融合留在短測入口。這組數據適用於短數學微批搭配固定 4096 重播。[短測入口](../results/diamondhill-perf/rocm/qwen35-9b-dp4/runs/az/run_training.sh) · [整步配對](../results/diamondhill-perf/rocm/qwen35-9b-dp4/runs/az/summary.json)

### 重用 DeltaNet 層重算時產生的中間值

在獨立的 FLA 0.6 副本，只對非重入 checkpoint 內的單列長序列保存 `W`、遞推狀態和更新後的 `V`。層重算時交由 autograd 保留，供該層的 DeltaNet 反向使用，省去反向內部再跑一次 WY 和正向狀態遞推。長度 4096／1318 的單算子反向中位數分別為 **7.05 → 5.99 ms** 和 **3.80 → 3.69 ms**。每種長度在兩顆 GCD 核對前向及 Q、K、V、decay、beta 全量梯度，數值一致。[算子測試](../results/diamondhill-perf/rocm/qwen35-9b-dp4/runs/ba/probe_gdn.py) · [獨立副本補丁](../results/diamondhill-perf/rocm/qwen35-9b-dp4/runs/ba/instrument_gdn.py)

9B DP4 兩臂各六步，每 rank 共重用 **360 次** 4096 位置及 **108 次** 1318 位置的中間值。兩個重播微批的反向中位數由 **8.49 降至 8.42 秒／步**，整步吞吐由 **2273.1 升至 2283.3 輸入位置／秒（+0.45%）**。前一輪同配置基準為 **2292.0 位置／秒**。兩臂最高保留顯存為 **60.11／60.16 GiB／GCD**，逐步指標、留出評估和完整 BF16 權重雜湊一致。整步差值落在基準的跨輪波動內，候選留在短測入口。[同輪配對](../results/diamondhill-perf/rocm/qwen35-9b-dp4/runs/ba/summary.json) · [執行腳本](../results/diamondhill-perf/rocm/qwen35-9b-dp4/runs/ba/run_training.sh)

### Writer FFN 副串流梯度累加

把每張卡的 16 個數學微批與第一個 4096 重播微批中，48 個 Writer FFN 投影的權重梯度排入最多四項的副串流佇列。按原順序加進現有 BF16 DDP 梯度緩衝，等寫入完成後才由最後一個重播微批觸發同步。在層 checkpoint 的反向用原始參數讀取梯度緩衝，並核對解包後的權重別名仍共用同一儲存區。[副串流實作](../results/diamondhill-perf/rocm/qwen35-9b-dp4/runs/bb/writer_overlap.py)

六步中每 rank 共分派 **4,896 次**副串流矩陣乘法。首步歸約後、裁切前，兩臂每個 rank 的 **48 個張量、合計 4.83 GB** Writer 梯度逐位元一致。逐步指標、留出評估和完整 BF16 權重雜湊也一致。[同步稽核及配對](../results/diamondhill-perf/rocm/qwen35-9b-dp4/runs/bb/summary.json)

同輪數學階段中位數由 **10.02 降至 9.88 秒／步**，第一個 4096 重播反向由 **3.98 增至 4.06 秒／步**。整步吞吐為 **2282.0 → 2286.6 輸入位置／秒（+0.20%）**，先前基準為 **2292.0 位置／秒**。峰值保留顯存由 **60.11 升至 60.79 GiB／GCD**。這個吞吐差值落在基準波動內，候選留在短測入口。[執行腳本](../results/diamondhill-perf/rocm/qwen35-9b-dp4/runs/bb/run_overlap.sh)

### 成對累加 4096 重播的詞表權重梯度

每次核心呼叫依原順序將兩塊梯度加進同一個 `248320 × 4096` 緩衝，每次加法都保留 BF16 捨入。掃描 28 種 tile 後，選定 **128 × 128、8 個 wave64** 的配置。HIP 0–3 各自用不同輸入核對完整梯度，全部 **1,017,118,720** 個元素逐位元一致，無暫存器溢出。兩塊累加耗時由 **11.33 降至 9.54 ms**。CPU 另外核對 1–9 塊的反向與尾塊寫回。[核心與掃描](../results/diamondhill-perf/rocm/qwen35-9b-dp4/runs/bc/tile.json) · [順序檢查](../results/diamondhill-perf/rocm/qwen35-9b-dp4/runs/bc/cpu-order.json)

路由暖機後，每個重播微批有 **47 次成對累加、1 次單塊寫回**，將累加核心呼叫由 **95 降至 48 次**。DP4 六步配對的重播反向中位數由 **8.49 降至 8.31 秒／步**，整步吞吐為 **2290.9 → 2307.7 輸入位置／秒（+0.74%）**。兩臂峰值保留顯存都是 **60.11 GiB／GCD**，逐步指標、留出評估和完整 BF16 權重雜湊一致。此數據涵蓋短數學加固定 4096 重播，候選由獨立短測入口啟用。[整步配對](../results/diamondhill-perf/rocm/qwen35-9b-dp4/runs/bc/summary.json) · [執行腳本](../results/diamondhill-perf/rocm/qwen35-9b-dp4/runs/bc/run_training.sh)

另外掃描 **48 種**三塊及四塊配置，每次比較同樣的 12 塊與六次成對累加。所有配置的完整梯度逐位元一致。兩種組大小的最快組合各用 **66.52／65.25 ms**，各自的成對對照為 **53.62／53.58 ms**。[分組掃描](../results/diamondhill-perf/rocm/qwen35-9b-dp4/runs/bd/probe-summary.json)

正式入口可同時加上 `--fused-replay-vocab-gradient --paired-replay-vocab-gradient`。成對旗標沿用 gfx90a、Qwen3.5-9B `dyn20_32`、BF16 ZeRO、`--context 4096 --batch-fineweb 1 --chunk 128 --retain-replay-vocab-rows 4096` 的啟用條件。啟動器會在預約 GCD 前拒絕單獨指定成對旗標。正式入口的首輪六步配對從 **2263.5 升至 2295.2 輸入位置／秒（+1.40%）**。[參數入口](../qwen_native_skip_sft.py) · [配對結果](../results/diamondhill-perf/rocm/qwen35-9b-dp4/runs/be/summary.json)

單算子交錯測量發現，初版共用矩陣乘法時把單塊部分梯度的 BF16 捨入提前，使原單塊核心約慢 **1.7%**。恢復原先的捨入位置後，舊版與最終版單塊核心的中位數均為 **5.68 ms**，成對原型與正式核心為 **9.62／9.62 ms**，四個 GCD 的完整梯度逐位元一致。用最終程式碼重跑六步得到 **2303.0 輸入位置／秒**、**8.31 秒／步**重播反向，以及 **60.11 GiB／GCD**峰值保留顯存。逐步指標、留出評估及完整權重雜湊與前一輪兩臂吻合。[最終版重跑與核心稽核](../results/diamondhill-perf/rocm/qwen35-9b-dp4/runs/bf/summary.json)

### 成對詞表梯度的副串流

讓副串流處理詞表權重梯度，主串流計算輸入梯度。每張 GCD 最多保留一組成對累加在途，最後發布詞表梯度給 DDP 前等副串流完成。四個 GCD 的 16 塊反向測例均通過完整輸入與詞表權重梯度的逐位元比對，模擬逐塊配置上游梯度時由 **137.19 降至 128.63 ms**。[單算子與配對](../results/diamondhill-perf/rocm/qwen35-9b-dp4/runs/bg/summary.json)

同輪 DP4 六步中，每 rank 啟用副串流 **470 次**，重播反向由 **8.31 降至 8.16 秒／步**，整步吞吐為 **2305.5 → 2316.2 輸入位置／秒（+0.46%）**。峰值保留顯存由 **60.11 升至 60.90 GiB／GCD**，兩臂峰值配置量都是 **59.58 GiB／GCD**。後續改由主串流等事件後回收緩衝，峰值保留量回到 **60.11 GiB／GCD**，重播反向為 **8.20 秒／步**，整步吞吐 **2301.6 輸入位置／秒**。三臂逐步指標、留出評估和完整 BF16 權重雜湊一致，兩種副串流候選留在實驗入口。[三臂結果及事件回收實作](../results/diamondhill-perf/rocm/qwen35-9b-dp4/runs/bh/summary.json)

### 成對計算詞表輸入梯度

把兩個 128 位置的上游梯度打包成批量矩陣乘法，兩塊以零批次步幅共用同一份詞表權重。各路徑按原位置寫入輸入梯度，覆蓋所有位置後交回該路徑的反向。四個 GCD 的 **12 組**複驗皆與逐塊計算逐位元一致，包含交叉熵產生的上游梯度。含打包中位數為 **7.26 → 4.53 ms**。CPU 也核對了五組路徑交錯及尾塊案例。[算子及覆蓋檢查](../results/diamondhill-perf/rocm/qwen35-9b-dp4/runs/bi/summary.json) · [候選實作](../results/diamondhill-perf/rocm/qwen35-9b-dp4/runs/bi/grouped_replay_dx.py)

沿用成對詞表權重梯度，每個重播微批另含 **48 次**成對輸入梯度矩陣乘法。獨立入口在 HIP 0–3 的同輪六步對照中，重播反向由 **8.36 降至 7.81 秒／步**，整步吞吐由 **2280.3 升至 2342.8 輸入位置／秒（+2.74%）**。上一輪同設定對照為 **2303.0 位置／秒**。兩臂的峰值保留和配置顯存皆為 **60.11／59.58 GiB／GCD**，逐步指標、留出評估和完整 BF16 權重雜湊一致。此配對使用短數學搭配固定 4096 重播。[配對數據](../results/diamondhill-perf/rocm/qwen35-9b-dp4/runs/bi/summary.json) · [執行腳本](../results/diamondhill-perf/rocm/qwen35-9b-dp4/runs/bi/run_training.sh)

在正式入口，將 `--paired-replay-vocab-input-gradient` 加到 `--fused-replay-vocab-gradient --paired-replay-vocab-gradient`。旗標沿用 gfx90a、9B `dyn20_32`、BF16 ZeRO、每 GCD 一列 4096 重播、詞表分塊 128 和全量重播詞表快取的條件。路由暖機結束後才會啟用。10 步配對的八個計時步各處理 **420,800 輸入位置、355,073 監督 token**，整步吞吐為 **2325.8 → 2387.5 輸入位置／秒（+2.65%）**，重播反向為 **8.36 → 7.79 秒／步**。兩臂的峰值保留和配置顯存皆為 **60.71／60.26 GiB／GCD**，逐步指標、首尾留出評估及完整 BF16 權重雜湊一致。[正式旗標](../qwen_native_skip_sft.py) · [10 步配對](../results/diamondhill-perf/rocm/qwen35-9b-dp4/runs/bj/summary.json)

同一旗標另跑完四步長數學壓測，包含 **64 個**合成的 4096 位置數學樣本，單份答案最多 **4037** 個監督位置。三個計時步的實際資料量與形狀計畫一致，達 **2482.1 輸入位置／秒**，峰值保留和配置顯存為 **60.77／60.25 GiB／GCD**，四步均未遇 OOM。[長數學壓測](../results/diamondhill-perf/rocm/qwen35-9b-dp4/runs/bj/summary.json) · [重跑入口](../results/diamondhill-perf/rocm/qwen35-9b-dp4/runs/bj/run_stress.sh)

### 成對計算詞表前向投影

把兩塊 128 位置的 BF16 特徵接在一起做一次詞表投影，沿用原來的損失與反向順序。四個 GCD 的 **8 組**成對測例均逐位元一致，包含拼接的中位數由 **5.50 降至 4.82 ms**。拼成三塊或四塊會改變 logits。批量矩陣乘法在各組皆逐位元一致，耗時與逐塊投影相近。另用 CPU 核對每路 1–7 塊的呼叫順序及梯度。[算子和順序檢查](../results/diamondhill-perf/rocm/qwen35-9b-dp4/runs/bk/summary.json)

兩臂各六步，以短數學搭配 4096 重播。每個暖機後的重播微批合併 **48 對**前向投影，重播前向由 **2.72 降至 2.59 秒／步**，反向均約 **7.80 秒／步**。整步吞吐為 **2356.1 → 2375.0 輸入位置／秒（+0.80%）**，峰值保留皆為 **60.11 GiB／GCD**。逐步指標、留出評估及完整 BF16 權重雜湊一致。整步增益仍在跨輪波動範圍內，前向合併留在獨立短測入口。[整步配對](../results/diamondhill-perf/rocm/qwen35-9b-dp4/runs/bk/summary.json) · [重跑腳本](../results/diamondhill-perf/rocm/qwen35-9b-dp4/runs/bk/run_training.sh)

### 4096 算子組合

在成對詞表反向上，疊加成對前向投影、融合 RMSNorm、融合 SwiGLU，以及直接寫出 BF16 梯度的 CE／Top-64 KL。損失核心用在已保留詞表投影的數學與重播分塊。HIP 0–3 的八步配對取後六步，每臂處理 **314,112 個輸入位置及 265,457 個監督 token**。整步吞吐為 **2378.4 → 2460.8 輸入位置／秒（+3.46%）**，監督吞吐為 **2010.0 → 2079.6 token／秒**。重播反向由 **7.80 降至 7.30 秒／步**，重播前向由 **2.71 降至 2.56 秒／步**，數學階段由 **9.81 降至 9.72 秒／步**。兩臂逐步指標、留出評估及完整 BF16 權重雜湊一致，最高保留顯存為 **60.11／60.07 GiB／GCD**。[配對與階段計時](../results/diamondhill-perf/rocm/qwen35-9b-dp4/runs/bl/summary.json)

算子組合另跑完四步長數學壓測。其中 64 題長度為 4096，單題最多 4037 個監督位置。峰值保留／配置顯存為 **60.73／60.25 GiB／GCD**，四步均無 OOM。相同長題資料的上一輪短測與本輪相比，訓練指標、留出評分及完整權重雜湊吻合。從本機執行 `python results/diamondhill-perf/rocm/qwen35-9b-dp4/runs/bl/launch.py` 可在 DiamondHill 的成對前向快照上另開一組相同短測。[長題壓測](../results/diamondhill-perf/rocm/qwen35-9b-dp4/runs/bl/summary.json) · [啟動器](../results/diamondhill-perf/rocm/qwen35-9b-dp4/runs/bl/launch.py)

正式入口以 `--fused-9b-sft` 啟用同一組算子。沿用 `--rocm --bf16-zero --mode dyn20_32 --context 4096 --batch-fineweb 1 --chunk 128 --retain-replay-vocab-rows 4096`，並搭配下列旗標。留出評估使用標準 decoder 與詞表損失。[旗標入口](../qwen_native_skip_sft.py) · [算子程式](../qwen9b_sft_operators.py)

```bash
--fused-replay-vocab-gradient --paired-replay-vocab-gradient \
--paired-replay-vocab-input-gradient --fused-9b-sft
```

正式入口的反序配對先跑加速組再跑對照，各八步、取後六步。整步吞吐由 **2361.5 升至 2460.0 輸入位置／秒（+4.17%）**，加速組最高保留顯存為 **60.07 GiB／GCD**。兩個執行順序的吞吐倍率幾何平均為 **1.0382×**。逐步指標、留出評分與完整 BF16 權重均與同輪對照及前一輪探針吻合。正式入口另完成四步長數學壓測，峰值保留顯存 **60.73 GiB／GCD**，數值與前一輪長題探針吻合。[正式入口複驗](../results/diamondhill-perf/rocm/qwen35-9b-dp4/runs/bm/summary.json) · [驗證腳本](../results/diamondhill-perf/rocm/qwen35-9b-dp4/runs/bm/run_production.sh)

### 4096 重播的因果卷積

在正式算子組合上，用 HIP 0 的 GPU events 量第二步的兩個重播微批。卷積前向共呼叫 **156 次**，其中 **120 次**長度為 4096、**36 次**為 1318，包含反向的活化重算。前向合計 **205.6 ms**、反向 **23.5 ms**。同一範圍的 DeltaNet 遞推前反向合計 **639.1 ms**，兩個重播微批前反向合計 **9.87 秒**。首次 ROCm trace 在第三步卡住，由 GPU events 取得上述讀數。[實際訓練計時](../results/diamondhill-perf/rocm/qwen35-9b-dp4/runs/bn/event-profile/events/replay-operator-events.json)

8,192 通道的四抽頭前向，在 4096 位置由約 **1.46 ms** 降至 **0.34 ms**。CPU 的 Triton 直譯器通過 **64 組**短序列、邊界遮罩和不同輸入布局。MI250 完整張量仍出現數值分岔。相同候選掃描 FP64 累加與 BF16 直接捨入，最快受測設定約 **0.35 ms**，兩個新種子的投影布局各有 **10／13 個**輸出偏離原版，分母均為 **33,554,432**。卷積前向候選保留在獨立探針。[算子、捨入與實際訓練計時](../results/diamondhill-perf/rocm/qwen35-9b-dp4/runs/bn/summary.json)

把 FP64 核心分岔也納入取樣後，PyTorch 對 **996 個**座標以 FP64 加總並轉成 BF16，全部吻合原版卷積。FP32 的最佳兩兩加總次序仍有 **152** 處不同，已有的 Triton FP64 核心仍有 **452** 處不同。此比對涵蓋兩個序列長度及三種布局或權重尺度。[擴大捨入檢查](../results/diamondhill-perf/rocm/qwen35-9b-dp4/runs/bn/conv-rounding-expanded.json)

將 Triton 的 FP64 累加張量交給 PyTorch 轉型，六組完整張量均吻合原版卷積，確認先前的差異出在輸出轉型。核心內明確保留 FP64 到 FP32、FP32 到 BF16 的兩次捨入後，**195,844 個**轉型邊界測例，以及 4096／1318 兩種長度、兩個種子、三種布局或尺度的完整卷積均逐位元一致。`64 × 64` 的配置在這兩種長度分別由約 **1.47／0.49 ms 降至 0.32／0.11 ms**。[累加與轉型隔離](../results/diamondhill-perf/rocm/qwen35-9b-dp4/runs/bo/conv-cast.json) · [單核心核對](../results/diamondhill-perf/rocm/qwen35-9b-dp4/runs/bo/conv-native-round.json)

HIP 0–3 的八步配對沿用原 FLA 反向。後六步每個 rank 以新核心執行 **720 次** 4096 位置及 **216 次** 1318 位置的卷積。整步吞吐為 **2462.6 → 2472.6 輸入位置／秒（+0.40%）**，重播反向由 **7.31 降至 7.24 秒／步**，峰值保留顯存 **60.07／60.11 GiB／GCD**。逐步指標、留出評分及完整 BF16 權重吻合。整步差值在此前的跨輪波動內，卷積核心保留於短測入口。[DP4 整步配對](../results/diamondhill-perf/rocm/qwen35-9b-dp4/runs/bo/conv-training-summary.json)

## 重跑短測

在 DiamondHill 上從探針程式所在的目錄執行。入口會等 HIP 0–3 的共享鎖。每個 rank 先比對 12 步原版融合 AdamW 的 BF16 權重與 FP32 狀態，再載入 9B 模型。啟動參數、步級 loss、每 rank 的本地優化器耗時及吞吐會寫入輸出目錄。[探針程式](../results/diamondhill-perf/rocm/qwen35-9b-dp4/probe.py)

```bash
base=/media/PM4500/skipllm/results/qwen35-9b-native-probe-20261206
probe_run=$(mktemp -d /tmp/skipllm-9b-dp4.XXXXXX)
cd "$base/dp4-sft-combined-20261206l"
PYTHONPATH="$base/code" /home/pc/anaconda3/envs/gemma4-cpu/bin/python -u probe.py \
  --out "$probe_run/arms" --steps 5 --warmup 1 \
  --arms gpu-tiled-save-math-projection \
  --resident-gib 9 --pinned-states --accumulation 2 \
  --gemm-table "$base/dp4-sft-gemm-20261206i/scan/tuned.csv"
```

重跑雙緩衝反序配對時，改從上述 `$base/dp4-sft-pipeline-repeat-20261207q` 執行，並將 `--arms` 設為 `gpu-tiled-save-math-projection-pipeline gpu-tiled-save-math-projection`。
