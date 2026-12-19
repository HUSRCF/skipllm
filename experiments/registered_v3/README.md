# Registered-v3 外部策略對照

本目錄提供可獨立使用的訓練、評測與 CPU 核對入口。訓練樣本來自 Registered-v3，Pilot 400 題和 Test 6,101 題使用 Registered-v2 題單。[12 月 19 日核查與結果](../../docs/report/dec19-comparisons.md)

## 先做兩個 CPU 預檢

在倉庫根目錄使用既有的 Qwen3.5 PyTorch 環境，Python 3.11 以上。訓練資料、原始輸出及模型權重保留在本機實驗儲存區，Git 只提供程式和彙總。搬遷模型目錄時可指定 `SKIPLLM_MODEL_08B` 和 `SKIPLLM_MODEL_4B`。檢查會核對註冊時的模型設定與 tokenizer 摘要。

```bash
export CUDA_VISIBLE_DEVICES="" HF_HUB_OFFLINE=1 OMP_NUM_THREADS=1
export SKIPLLM_REGISTERED_V2="$DATASETS/skipllm-math-cot/registered-v2"
exp=experiments/registered_v3
python -B "$exp/followup/check_gate.py"
python -B "$exp/followup/d32.py"
python -B experiments/segmented_decode/check_cpu.py
python -B "$exp/followup/timing.py" --scale 08b --require-ready
python -B "$exp/followup/timing.py" --scale 4b
```

兩個預檢只讀題幹和既有模型紀錄，報告放在 `results/qwen35-v3-followup-20261219/`。每次都重新檢查，沒有派工、計時或自動啟動功能。預設可將缺件狀態寫成 JSON，使用 `--require-ready` 時缺件會回傳非零退出碼。自動化只能採用當次成功執行的回執。

### 0.8B d32 的身份

- 固定 Test 6,101 個互異 ID、32 個跨步分片、貪心、關閉 thinking、生成上限 384。事後敏感度分析須與主表的原鎖點 2.40625 分列，並報告 Test 實測深度。
- [當時的鎖定表](../../results/qwen35-08b-v3-endgame/locked-tau-star-08b.json)將計時欄位 `dynamic-online-d32` 指到 `cot-warmup-online-d31`，其門檻為 2.0。真正的 `cot-warmup-online-d32` 有 400 筆原始輸出、57,524 次解碼決策，19,233 次走 24 層。首詞由全深預填產生，計算解碼均深時排除。
- 舊 d32 沒有保存純量門檻。後續在原 BF16 後端使用 [replay_trial](followup/replay.py) 逐題重播 Pilot。模型在每步強制沿用原始深淺決策，重新貪心產生詞元並記錄 Writer 分數。回執包含預檢報告的 `identity` 及 400 筆函式回傳值構成的 `trials`。以 `d32.py --pilot-replay FILE --require-ready` 核對每題 ID、逐詞輸出和全部決策。不得使用正確率挑門檻。
- 判斷式為 `score > tau`，可行區間為左閉右開的 `[max(shallow), min(deep))`。空區間、非有限值、樣本錯配和 d31 別名一律拒絕。事先約定只取左端點作「Pilot 等價重建」，不能據此宣稱找回歷史純量。若日後找到有來源的原始值，仍需獨立驗證。沒有回執時停在 `pending_pilot_replay`。

### HardTrunc 與 Dynamic-online 同卡計時

沿用 0.8B 歷史 48 題分層 Pilot 的順序，種子 719，兩個尺度共用這份題單。動態臂採註冊門檻，0.8B 為 2.40625，4B 為 2.875。固定臂各用本身的最佳權重。4B 須待 HardTrunc24 的完整訓練回執，禁止代入中段剪枝的 Static24。

正式計時規格為一張獨占 RTX 4090、BF16、SDPA、batch 1、每 8 題輪換、六個區塊。四個條件各測一次整份題單，區塊順序成對反轉。Eager 與分段 CUDA Graph 要求同臂、同題逐詞、逐層和停止原因一致。模型載入、分詞、預熱及建圖排除在外。首詞時間含完整預填和首詞選擇，解碼按其餘詞元總時間除以解碼步數，另報整題均值、P50、P90、截斷、峰值顯存及每題累計解碼層次數。速度比與區間以同題配對計算。CPU 測試驗證分段、重設、快取與原始模型的一致性，實卡捕獲及速度另驗。

## 重現已完成的核查

```bash
python -B "$exp/check_pairs.py"
python -B "$exp/check_replay.py" "$DATASETS/skipllm-math-cot/registered-v3"
export SKIPLLM_AUDIT_OUT="$(mktemp -d)"
for part in rescore train_check pairs checks pilot; do
  python -B "$exp/audit/$part.py" || exit 1
done
```

完整重判會讀取 Registered-v2 已公開的答案與五臂原始生成，請使用獨立的本機輸出目錄並保持 Python 斷言開啟。逐題中間檔留在本機。公開對照以 HardTrunc18 減參照臂為方向。復現程式採原始資料路徑，需要原實驗儲存區。只核對公開摘要可執行 `python3 docs/report/export-evidence.py --check`。

## 訓練與評測程式

- [訓練器](qwen_v3_external_baselines.py)提供 HardTrunc、RandomDepth 與共享輸出頭多出口基線。這些是本專案實作的受控對照。DP8 每步 64 個監督樣本，0.8B 每卡 2 × 4、4B 每卡 1 × 8，四行重播在八卡按標籤區間分工，後半行保留完整左側前文。
- [評測器](qwen_v3_external_baselines_eval.py)提供 `calibrate-subval` 和 `eval-panel`。後者顯式指定 `--registry`，題號對齊後計算候選減參照的差及 McNemar 檢驗。查閱各子命令的 `--help` 可取得參數。
- 程式包含建立 ZeRO 前設定可訓練參數、修復重播前文、判分方向和事後路由驗證的修正。線上佇列專用的單次重啟分支留在原執行目錄。這套外部訓練器沒有通用的中途優化器續訓功能。
