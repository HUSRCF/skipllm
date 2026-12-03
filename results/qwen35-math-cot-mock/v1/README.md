# Qwen3.5 CoT 蒸餾 Mock Batch

`b8-t512.npz` 是一個可在 DiamondHill 直接讀入的合成微批次。樣本由固定種子生成，包含 1,095 個受監督位置。學生詞表寬 248,320，隱藏寬 1,024。這份資料可直接提供既有 `student_terms` 的稀疏分布目標。正式訓練入口目前仍在線上計算教師分布，離線快取需接入 `loss_batch`。

## DiamondHill 驗證

```bash
cd /media/PM4500/skipllm/math-cot-mock-v1
/home/pc/anaconda3/envs/gemma4-cpu/bin/python qwen_math_cot_mock.py b8-t512.npz
```

選定空閒 GCD 後，可以使用 ROCm PyTorch 的 `cuda` 裝置執行現有 BF16 詞表損失與反向。`--offset 1024` 會測到最後一個 71-token 分塊。

```bash
export PYTHONPATH=/media/PM4500/skipllm/qwen35-reader-pilot/scale-preflight/formal-code
/home/pc/anaconda3/envs/gemma4-cpu/bin/python qwen_math_cot_mock.py b8-t512.npz --device cuda --chunk 512
/home/pc/anaconda3/envs/gemma4-cpu/bin/python qwen_math_cot_mock.py b8-t512.npz --device cuda --offset 1024 --chunk 512
```

## 輸入與對齊

| 欄位 | Mock 形狀與型別 | 用途 |
| --- | --- | --- |
| `tokens` | `[8, 513] int32` | `tokens[:, :-1]` 是 `[8, 512]` 輸入，`tokens[:, 1:]` 是下一 token 標籤 |
| `prompt_lengths`, `valid_lengths` | 各 `[8] int32` | 題目前綴與完整有效序列的長度。結尾使用 EOS `248046`，右側補 PAD `248044` |
| `loss_mask` | `[8, 512] bool` | 只在解答與 EOS 的預測位置為真，包含 `####` 行 |
| `target_indices` | `[1095] int32` | 以列優先展平 `loss_mask` 後取得的索引 |
| `teacher_ids` | `[1095, 64] int32` | 每個有效位置的教師 Top-64 token ID |
| `teacher_logp` | `[1095, 65] float32` | 前 64 欄對齊 IDs，最後一欄是其餘詞表的合計 log 機率，每列 `exp().sum()` 為 1 |

學生兩條路徑各輸出 BF16 `[8, 512, 1024]`。依 `target_indices` 選出有效位置後，詞表投影每塊最多 `[512, 1024] @ [1024, 248320]`。尾塊需要支援有效 token 數不足 512 的情況。`student_terms` 的 `gather` 索引要轉 `torch.int64`。共享 KV 各為 `[8, 2, 512, 256]`，Reader 的 Q 為 `[8, 8, 512, 256]`。投影用 BF16，詞表正規化、KL 和 loss 歸約用 FP32。

## 正式訓練與資料 I/O

1. **整理序列。** 用 `student_prompt + "\n" + completion` 做純文字 tokenization，再加 EOS。9B 與 0.8B 的 tokenizer 檔案雜湊一致。蒸餾使用相同 token 序列和因果位移，題目前綴提供上下文，解答與 EOS 提供損失。先採每列一題、右補齊的布局。現有 7,907 條在這個版式下只有 2 條超過 513 tokens，長列可走較長的 bucket。
2. **離線教師。** 強教師以 BF16 打分，只落盤有效位置的 Top-64 IDs 與 65 個 log 機率。用全詞表 FP32 `logsumexp` 定錨，尾桶涵蓋 Top-64 之外的機率。若限制生成控制符，保留 EOS 並在同一個教師分布上計算 Top-K 與正規化。硬標籤始終由 `tokens` 右移得到，涵蓋答案 token 落在教師 Top-K 以外的情形。
3. **學生目標。** 動態 `15↔24L` 與固定 `18L` 從各自 `scale-1b` 權重接續。可沿用上一輪 `.3 CE + .7 KL(student ∥ teacher)` 做對齊。動態組短路徑乘原有權重，路由用 `KL(teacher ∥ short) − KL(teacher ∥ deep)` 的停止梯度目標回傳 Writer。兩臂使用同一資料順序。DP4 從每 GCD B8、T512 和 512-token 詞表分塊起步。有 padding 時以全域有效 token 數做分母，避免各 rank 的有效位置密度改變權重。
4. **順序讀取。** 正式快取分 shard 存 `int32` token 列、每列長度、`int64` 行偏移量與緊湊的兩個教師陣列。每個 shard 可用只讀 mmap，依行偏移讀連續的有效位置，批次透過 pinned buffer 預取到裝置。每個有效位置的教師 payload 是 **516 bytes**。Mock 每 GCD 微批約 **0.565 MB**，全部 4,096 位置有效時約 **2.11 MB**。這批約 102 萬解答 tokens 對應約 **0.53 GB** 教師 payload，後續各 epoch 可重用同一份快取。
