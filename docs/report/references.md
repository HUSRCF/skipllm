# 研究文獻與資料來源

## 動態深度及混合注意力

| 文獻 | 報告中的定位 |
| --- | --- |
| Adaptive Computation Time，Graves，2016 | 循環計算可學習停止。提供依輸入分配步數的先行範例。 [論文](https://arxiv.org/abs/1603.08983) |
| LayerDrop，Fan et al.，2020 | 以結構化深度 dropout 訓練可以裁減的 Transformer。提供固定子網路與深度訓練的相關控制。 [論文](https://arxiv.org/abs/1909.11556) |
| CALM，Schuster et al.，NeurIPS 2022 | 在生成時依局部信心提早退出，討論未計算歷史表示及序列級品質約束。SkipLLM 以常駐 tail 和跳過中段的狀態凍結實作。 [論文](https://papers.neurips.cc/paper_files/paper/2022/hash/6fac9e316a4ae75ea244ddcef1982c71-Abstract-Conference.html) |
| Mixture-of-Depths，Raposo et al.，2024 | 依序列位置分配各層算力，以容量限制形成 token 路由。對照本專題由固定前綴作一次先驗決策。 [論文](https://arxiv.org/abs/2404.02258) |
| Learning to Skip the Middle Layers of Transformers，Lawson 與 Aitchison，2025 | 學習從中間向外跳過不同長度的層組。 [論文](https://arxiv.org/abs/2506.21103) |
| FlexiDepth，Luo、Wang 與 Yan，COLM 2025 | 在凍結的 Transformer 上使用路由器與適配器，量出不同詞元角色的深度需求。 [會議論文](https://proceedings.colm.cc/paper_files/paper/2025/hash/a5f2dc873f2971491d34b0e797411d82-Abstract-Conference.html) |
| LayerSkip，Elhoushi et al.，ACL 2024 | 透過 layer dropout 及中間早退損失產生可早退或自投機的模型。其 fast decoding 基準可與本專題依狀態快取保留的方式並列。 [論文](https://aclanthology.org/2024.acl-long.681/) |
| YOCO，Sun et al.，NeurIPS 2024 | Decoder-decoder 只建立一次共享 KV。對應原生 Reader 與 `web250m` 探索線。 [論文](https://arxiv.org/abs/2405.05254) |
| Gated Delta Networks，Yang et al.，2024／2025 | Gated DeltaNet 的線性遞迴狀態與混合注意力塊是保存快取的對象。 [論文](https://arxiv.org/abs/2412.06464) |
| Qwen3.5，Qwen Team，2026 | 模型卡列出隱藏維、層深、KV 頭與輸出頭，實驗按各模型實際版本的 SHA 追溯。 [官方發布](https://qwen.ai/blog?id=qwen3.5) · [0.8B](https://huggingface.co/Qwen/Qwen3.5-0.8B) · [4B](https://huggingface.co/Qwen/Qwen3.5-4B) · [9B](https://huggingface.co/Qwen/Qwen3.5-9B) |

論文應定位在**保留原生 GDN／全注意力、一次先驗決策、跳中段而持續運行 tail，以及用有序 Gather–Scatter 對齊推理狀態**的組合。共享 KV 與原生跳層各自有訓練、記憶體與生成取捨。當前實驗支撐在列出的資料、模型和硬體上比較，與其他工作跨面板的絕對分數需對齊模板和抽樣法。

## 主要資料與評測

| 來源 | 在專題中的用途 |
| --- | --- |
| FineWeb／FineWeb-Edu | 網頁預訓練、同資料／同訓練時間 CE 與 BPB、通用長塊重播。 [FineWeb 原始資料](https://huggingface.co/datasets/HuggingFaceFW/fineweb) · [FineWeb-Edu](https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu) |
| FineMath-4plus | 數學長語料的 seam 適應與重播。 [原始資料與版本](https://huggingface.co/datasets/HuggingFaceTB/finemath) |
| GSM8K，Cobbe et al.，2021 | 訓練、分層內部留出與官方 1,319 題終測。 [論文](https://arxiv.org/abs/2110.14168) |
| Hendrycks MATH，2021 | L1–5 數學，保留 [asy] 標記、按難度和圖碼切片。 [論文](https://arxiv.org/abs/2103.03874) |
| MathQA，Amini et al.，2019 | 從選項核對參考值後做開放式數值解題。 [論文](https://aclanthology.org/N19-1245/) |
| MATH-500 | 完整 500 題描述性對標及非重疊 162 題長推導計時。 [資料卡](https://huggingface.co/datasets/HuggingFaceH4/MATH-500) |
| OlympiadBench，2024 | 中英雙語、數學與物理的開放文本題。證明題的生成另報。 [原始 repo](https://github.com/OpenBMB/OlympiadBench) |
| NuminaMath 1.5、DeepScaleR、DAPO、Nemotron | 擴建開放式數學題源，依實際分割與簽章引用。 [NuminaMath](https://huggingface.co/datasets/project-numina/NuminaMath-1.5) · [DeepScaleR](https://huggingface.co/datasets/agentica-org/DeepScaleR-Preview-Dataset) · [DAPO](https://huggingface.co/datasets/BytedTsinghua-SIA/DAPO-Math-17k) · [Nemotron](https://huggingface.co/datasets/nvidia/Nemotron-RL-math-OpenMathReasoning) |
| WebInstruct-verified | 可核驗的跨理科計算，整理為科目、單位和答案型別。 [資料卡](https://huggingface.co/datasets/TIGER-Lab/WebInstruct-verified) |
| KodCode、APPS、TACO 等 | Callable 與標準 I/O 程式題，以及執行追蹤的來源。 [KodCode](https://huggingface.co/datasets/KodCode/KodCode-V1) · [APPS](https://huggingface.co/datasets/codeparrot/apps) · [TACO](https://huggingface.co/datasets/BAAI/TACO) |
| EvalPlus，Liu et al. | HumanEval+ 164 和 MBPP+ 378，每次以全部加強測例核對。 [論文](https://arxiv.org/abs/2305.01210) · [實作與基準](https://github.com/evalplus/evalplus) |
| SciBench，Wang et al. | 大學層級數值解題，輸出保留單位正規化和容差口徑。 [論文](https://arxiv.org/abs/2307.10635) |
| GPQA，Rein et al. | Diamond 198 題，逐題固定重排選項。 [論文](https://arxiv.org/abs/2311.12022) |
| LAMBADA、ARC、PIQA、HellaSwag | 末詞預測與常識選擇，用於短答案與文本預訓練線。 [LAMBADA](https://aclanthology.org/P16-1144/) · [ARC](https://arxiv.org/abs/1803.05457) · [PIQA](https://arxiv.org/abs/1911.11641) · [HellaSwag](https://aclanthology.org/P19-1472/) |

公開題庫的倉庫名稱及常見使用口徑會有差異。專題使用的精確題數、分割與 cap 由每個實驗 manifest 確定，尤其是本機名為 `minerva_math` 的 5,000 題 Hendrycks MATH 全集。 [方法與資料版本](methods-and-data.md)
