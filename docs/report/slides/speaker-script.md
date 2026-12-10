# SkipLLM 口頭報告演講稿與中英雙語逐頁梗概
**State-Preserving Selective Layer Skipping for Hybrid Reasoning Models**  
**DSAA 2012 Deep Learning (Fall 2026) · Siming HUANG**  
對應投影片：[`SkipLLM_Slides_Siming_HUANG.pptx`](SkipLLM_Slides_Siming_HUANG.pptx)（基於 HKUST(GZ) 官方母版的可編輯 PPTX，每頁已內嵌本稿至 Presenter Notes；配套 [`SkipLLM_Slides_Siming_HUANG.pdf`](SkipLLM_Slides_Siming_HUANG.pdf)，共 15 頁主投影片＋1 頁參考文獻頁）

---

## 錄製規格與節奏指引（Recording & Pacing Checklist）

- **目標總時長**：**9 分 10 秒 – 9 分 35 秒**（嚴格落在課程要求的 **8:00–10:00** 硬時限內，預留約 25–50 秒緩衝防止超時扣分；全稿口播實測約 **1,275 詞**，按 `135–140 words/min` 自然語速朗讀約 **9 分 15 秒**）。
- **錄製規範（依 Rubric §2.3）**：`16:9` 比例、`1080p` MP4、清晰無底噪；**建議開啟人像鏡頭（Talking Face）**；換頁與講圖時配合稿內 `[Pointer cue]` 用游標引導視線。

---

## Slide 1 — Title & Core Research Question (`0:00–0:38` · 38s · 90 words)

### 雙語梗概 / Bilingual Synopsis
- **中文梗概**：開場點題，提出本專題的核心可證偽問題——能否在保留混合架構（`3×Gated DeltaNet + 1×Full-Attention`）原生遞迴與 KV 狀態的前提下，以單次前向按 token 動態跳過中段層，在 `batch=1` 實測延遲下顯著擊敗等層靜態剪枝且不損傷全深能力，並用底部三張指標卡預告跨三尺度主結果。
- **English Synopsis**: Introduce the project title and core falsifiable research question: whether a stateful hybrid decoder (`3×Gated DeltaNet + 1×Full-Attention`) can allocate depth token-by-token in a single pass without corrupting recurrent/KV states or full-depth capacity. Preview the three headline results across 0.8B, 4B, and 9B scales.

### Spoken Script (Verbatim)
> Hello everyone. Today I am presenting **SkipLLM: State-Preserving Selective Layer Skipping for Hybrid Reasoning Models**.
>
> *[Pointer cue: Highlight the Core Research Question box]*  
> Our central question is: during chain-of-thought decoding, can a stateful hybrid model—combining Gated DeltaNet recurrences and full attention—allocate depth *token by token* in one forward pass, preserving recurrent state fidelity and full-depth accuracy while beating equal-latency static pruning?
>
> *[Pointer cue: Sweep across the three bottom metric cards]*  
> Across 0.8B, 4B, and 9B models, SkipLLM delivers **1.30 to 1.32 times** end-to-end `batch=1` RTX 4090 speedup—up to **1.332 times per token**—beats static pruning by **6.3 to 18.2 points**, and preserves full-depth math and coding accuracy.

---

## Slide 2 — Motivation: Uneven CoT Compute Meets Stateful Hybrid Decoders (`0:38–1:22` · 44s · 103 words)

### 雙語梗概 / Bilingual Synopsis
- **中文梗概**：左欄說明單請求 CoT 解碼受限於逐詞權重讀取頻寬，而推導中僅約 30% 詞元涉及新數值求值或分支推理，約 70% 為語法連接詞與末行照抄答案；右欄揭示為何混合模型不能直接套用無狀態跳層——我們將 Qwen3.5-0.8B 上層替換為共享 KV Reader 的前導實驗使數學準確率暴跌 29 個百分點。
- **English Synopsis**: Contrast uneven token-level compute demand in CoT decoding (~30% hard evaluations vs. ~70% boilerplate and final-answer copying) against the state-consistency barrier in hybrid models, highlighted by our pilot failure where a stateless shared-KV retrofit collapsed 0.8B math accuracy by 29.0 percentage points.

### Spoken Script (Verbatim)
> Why is this important? Single-stream `batch=1` reasoning is memory-bandwidth bound because every token reads all model weights. Yet token difficulty is highly uneven: roughly 30 percent of tokens compute new right-hand-side values or symbolic branches, while 70 percent emit syntax or copy an already-derived answer after `####`. Static pruning cuts every token equally, severing upper-middle reasoning circuits.
>
> *[Pointer cue: Point to the amber box on the right]*  
> However, hybrid models like Qwen3.5 repeat three Gated DeltaNet layers and one full-attention layer, maintaining an evolving matrix state $S_t$ and causal convolution buffer. When we retrofitted a stateless shared-KV reader onto Qwen3.5-0.8B, math accuracy collapsed from **36 percent to 7 percent**—proving recurrent states must be preserved.

---

## Slide 3 — Related Work Positioning & Falsifiable Hypotheses (`1:22–2:02` · 40s · 92 words)

### 雙語梗概 / Bilingual Synopsis
- **中文梗概**：透過五類方法定位矩陣將 SkipLLM 與早退法（CALM/SkipDecode）、批次容量路由（MoD）、共享 KV（YOCO/SwiftKV）及自投機驗證（LayerSkip/EAGLE）區隔開，並明確列出貫穿全文的三個可證偽假說 H1（快取等價與同成本優勢）、H2（語義算力分流）與 H3（多檔細粒度緩衝）。
- **English Synopsis**: Position SkipLLM against early-exit, batch-capacity token routing, shared-KV architectures, and lossless speculative verification, then state the three falsifiable hypotheses (H1–H3) tested throughout our empirical study.

### Spoken Script (Verbatim)
> Slide 3 positions SkipLLM against prior work.
>
> *[Pointer cue: Scan rows of the top comparison table]*  
> Early-exit methods like CALM leave deeper KV caches empty for later tokens, while SkipDecode forces exit depth to decay monotonically—failing when hard arithmetic appears late. Mixture-of-Depths relies on batch pretraining caps, shared-KV retrofits collapse on hybrid states, and speculative verifiers like EAGLE still read all layers during verification.
>
> *[Pointer cue: Highlight the teal SkipLLM row and H1–H3 cards]*  
> SkipLLM instead pairs a state-frozen middle bypass with a permanent Tail in one `batch=1` pass, testing three hypotheses: **H1**, exact cache parity and equal-latency dominance; **H2**, label-free semantic routing; and **H3**, multi-gear granularity.

---

## Slide 4 — Methodology I: State-Frozen Middle Bypass & Nested Multi-Gear (`2:02–2:50` · 48s · 112 words)

### 雙語梗概 / Bilingual Synopsis
- **中文梗概**：結合架構圖講解 `Writer–Middle–Tail` 週期對齊切分：Prefill 全層執行初始化狀態；解碼時由常駐 Writer 輸出經輕量路由器做一次先驗決策，走淺路時原地凍結中段 GDN 矩陣狀態、卷積窗並省略中段 KV 寫入，走深路及常駐 Tail 始終使用真實全域位置 $p_i$ 做 RoPE 旋轉；右側給出四檔嵌套（`20/24/28/32L`）擴展與 `23.6L` 等預算公式。
- **English Synopsis**: Walk through the cycle-aligned `Writer–Middle–Tail` architecture: full-depth prefill initializes all states, shallow decode steps freeze middle GDN/conv/KV states in place while preserving true global RoPE indices $p_i$ in both Middle and Tail, and nested four-layer blocks extend binary routing to four gears (`20/24/28/32L`) at the same 23.6-layer budget.

### Spoken Script (Verbatim)
> Let's examine the inference architecture on Slide 4.
>
> *[Pointer cue: Trace Writer -> Router -> Middle / Bypass -> Tail]*  
> Respecting Qwen3.5's four-layer hybrid cycle, we split the 32-layer backbone into a permanent 16-layer **Writer**, an optional 12-layer **Middle** span, and a permanent four-layer **Tail**. Prompt prefill executes all layers to initialize every cache. At decode step $i$, a tiny router reads $h_i^{(w)}$.
>
> On roughly 70 percent of steps, we bypass the Middle span—holding its DeltaNet matrix $S_i = S_{i-1}$ and convolution window frozen while omitting Middle KV insertion. Whenever deep execution resumes, both Middle and Tail apply RoPE at the **true global position $p_i$**, avoiding phase drift. Splitting the Middle span into three nested four-layer blocks further gives four gears—20, 24, 28, and 32 layers—at the same 23.6-layer budget.

---

## Slide 5 — Methodology II: Sample-Isolated Gather–Scatter & Self-Distillation (`2:50–3:32` · 42s · 99 words)

### 雙語梗概 / Bilingual Synopsis
- **中文梗概**：說明如何在不寫逐詞串行迴圈的前提下讓訓練對齊稀疏狀態推理：`Gather` 抽取有序活躍子序列並在樣本邊界嚴格隔離注意力、GDN 遞迴與四階因果卷積，`Scatter` 拼回跳過詞元送入 Tail（1,383 步 FP32 驗證達 100% Top-1 一致）；右欄介紹省顯存的 Top-64＋尾桶自蒸餾損失與兩階段凍結接縫預熱（避免全參預適應造成 6.5 個百分點的能力退化）。
- **English Synopsis**: Explain how parallel sample-isolated Gather–Scatter training reproduces sequential state-frozen decoding (100% FP32 top-1 agreement across 1,383 steps), paired with memory-efficient top-64 + tail-bucket KL self-distillation and two-stage frozen-backbone seam warmup.

### Spoken Script (Verbatim)
> How do we train this in parallel without token loops?
>
> *[Pointer cue: Point to the left column]*  
> On Slide 5, **Gather–Scatter** gathers only prompt and routed response tokens in order with their original positions, processes them through sample-isolated Middle layers, and scatters them back alongside skipped Writer states into the Tail. Across 1,383 FP32 decode steps, this matches sequential cached decoding with **100 percent top-1 agreement**.
>
> *[Pointer cue: Point to the right loss box]*  
> We jointly train full, short, and interleaved paths using memory-efficient **top-64 plus tail-bucket KL distillation**, whose top-30-percent quantile supervises the router without step labels. A brief Stage-1 seam warmup freezes the Writer and output head first, preventing early gradient shock to pretrained circuits.

---

## Slide 6 — Experimental Setup: Decontaminated CoT Data & Four-Arm Control (`3:32–4:06` · 34s · 80 words)

### 雙語梗概 / Bilingual Synopsis
- **中文梗概**：交代三代訓練資料規模與清洗防線（從 `v3` 6.3 萬題擴至 `9B` 12.5 萬道跨數學、理科、沙箱驗證程式碼題，剔除 265 道錯標題、模板感知去重及 48,808 條輸出零倒退統一判分器），並在右欄定義四臂嚴格配對規程（`Native`、`Dynamic-full`、`Static`、`Dynamic-online`）與 `sub-val` 預先鎖閾原則。
- **English Synopsis**: Summarize our three-generation decontaminated CoT training pools scaling up to 125,369 verified Math, Science, and Code problems, our unified zero-regression answer verifier, and the pre-registered four-arm paired evaluation protocol.

### Spoken Script (Verbatim)
> Slide 6 outlines our data pipeline and controls. Compact derivation prompts cut teacher truncation from 76 to 18 percent. We scaled decontaminated training pools from **63 thousand** math items in `v3` to **125.4 thousand** verified Math, Science, and Python Code problems for `9B`, quarantining 265 mislabeled items and auditing all 48,808 `v3` outputs with **zero true-to-false verifier regressions**.
>
> *[Pointer cue: Point to the Four-Arm table]*  
> Every benchmark pairs four matched-stream arms—**Native**, **Dynamic-full**, **Static**, and **Dynamic-online**—with $\tau^*$ locked strictly on `sub-val` before unsealing test sets.

---

## Slide 7 — Main Results I: Sealed 6,101-Item Test & Multi-Scale Dominance (`4:06–4:50` · 44s · 96 words)

### 雙語梗概 / Bilingual Synopsis
- **中文梗概**：展示第一個核心實證結果——左圖森林圖匯總 `0.8B`、`4B v3`、`4B v4` 與 `9B` 四個鎖定工作點的配對信賴區間全部顯著大於零；右表在封存 6,101 題終測上證明 `0.8B` 與 `4B` 線上組分別以更淺均層淨勝靜態組 `+6.33 pp` 與 `+11.05 pp`（淨贏 674 題），且全深組與單路徑 Native 持平甚至在 MATH 微超 `+1.42 pp`，確證零容量稅（驗證 H1）。
- **English Synopsis**: Present our primary multi-scale results: the four-point paired confidence-interval forest plot and the sealed 6,101-item `v3` table showing `+6.33 pp` (0.8B) and `+11.05 pp` (4B) gains over static pruning alongside zero full-depth capacity tax, confirming Hypothesis H1.

### Spoken Script (Verbatim)
> Now let's look at the main results on Slide 7.
>
> *[Pointer cue: Point to the left forest plot, then the right table]*  
> On the sealed **6,101-question `v3` test**, 0.8B online routing uses 17.55 layers and beats Static18 by **plus 6.33 percentage points**. On 4B, online routing at 23.65 layers beats Static24 by **plus 11.05 percentage points**—winning 674 net problems ($p = 2.6 \times 10^{-68}$) at slightly lower wall-clock time.
>
> Meanwhile, running the dynamic checkpoint at full depth reaches **72.61 percent** versus **71.86 percent** for single-path Native32, even edging ahead by 1.42 points on MATH—confirming **no full-depth math capacity tax** and validating Hypothesis H1.

---

## Slide 8 — Main Results II: Unseen Competitions & RTX 4090 `batch=1` Speedup (`4:50–5:30` · 40s · 87 words)

### 雙語梗概 / Bilingual Synopsis
- **中文梗概**：展示 4,337 道去重公開未見高難度競賽題與單張獨占 RTX 4090 的 `batch=1` 計時：左圖在 162 道長推導題上呈現 `4B-v4 Online` 整題耗時 `8.95s`（較 Native32 快 `1.320×`、且快於 Static24 的 `9.06s`）；右欄給出 `9B` 在同面板 `+7.91 pp` 的淨勝，並明確區分單詞元純解碼加速 `1.332×`（`28.41` vs `37.83 ms/tok`）與整題端到端加速 `1.304×`（`3.82s` vs `4.98s`，因生成略長較 Static24 的 `3.75s` 慢約 `1.9%`）。
- **English Synopsis**: Report accuracy on 4,337 unseen competition problems alongside isolated RTX 4090 `batch=1` timings: `4B-v4` achieves a `1.320×` end-to-end per-problem speedup (`8.95s` vs. `11.82s`, faster than Static24's `9.06s`), while `9B` expands the competition gain to `+7.91 pp` with `1.332×` per-token decode speedup and `1.304×` per-problem speedup over Native32 (`+1.9%` vs. Static24).

### Spoken Script (Verbatim)
> Slide 8 tests **4,337 unseen competition problems** from non-overlapping MATH, OlympiadBench, and AMC, paired with isolated RTX 4090 `batch=1` timings.
>
> *[Pointer cue: Point to the scatter plot on the left]*  
> On 162 long-derivation MATH-500 items, **4B-v4 Online** finishes in **8.95 seconds**—**1.32 times faster** end-to-end than Native32 and slightly faster than Static24—while beating Static24 by **plus 4.36 points** overall and **plus 10 points** on MATH-500.
>
> *[Pointer cue: Point to the 9B cards on the right]*  
> At **9B**, online routing expands the competition gain to **plus 7.91 points**, running **1.332 times faster per token** and **1.304 times faster per problem** than Native32, within two percent of Static24's per-problem time.

---

## Slide 9 — Mechanistic Proof: 5-Arm Falsification & Real Token-Routing Trace (`5:30–6:12` · 42s · 95 words)

### 雙語梗概 / Bilingual Synopsis
- **中文梗概**：驗證路由收益確實來自「算力投向何處」（H2）：左表固定同一份權重與平均層數做五臂反事實對照，先驗路由不僅大幅擊敗隨機、週期與前傾策略，還比「見數字就走深」的字面規則高出 `+8.61 pp`，在 6,101 題上首次求值數字相對末行抄答案數字的走深分流比達 `31–35×`；右框展示 `9B` 真實題目逐詞元著色軌跡，直觀呈現求值位走 `32L`、末行 `#### 1080` 全走 `20L`，以及 `Static24` 因跳步算錯而提前結束的反例。
- **English Synopsis**: Falsify alternative explanations on fixed checkpoint weights (H2): learned prior routing beats random, periodic, front-loaded, and digit-literal heuristics by `+8.61` to `+20.04 pp` with `31–35×` RHS-versus-copy separation, illustrated directly by a verbatim color-coded 9B decode trace.

### Spoken Script (Verbatim)
> Slide 9 tests *why* routing works by holding checkpoint weights and layer budget fixed across five policies.
>
> *[Pointer cue: Point to the left 5-arm table]*  
> Our learned router beats random, periodic, and positional schedules by 12 to 20 points, and beats a **digit-literal rule** by **plus 8.61 points** on 4B. Across 6,101 test items, newly computed first right-hand-side numbers route deeply **31 to 35 times** more often than copied final numbers, confirming Hypothesis H2.
>
> *[Pointer cue: Point to the right trace box]*  
> In the real 9B trace on the right at exactly 24.00 layers, blue 32-layer compute fires on newly evaluated `18` and `108`, while all seven tokens of `#### 1080` skip at 20 layers—whereas Static24 makes an erroneous shortcut stop.

---

## Slide 10 — Granularity Analysis: Four-Tier Nested Skipping (`20/24/28/32L`) (`6:12–6:50` · 38s · 82 words)

### 雙語梗概 / Bilingual Synopsis
- **中文梗概**：展示四檔嵌套跳層（`20/24/28/32L`）對二元 12 層斷崖的彌合效應（驗證 H3）：左圖同權重深度階梯顯示四檔在 `23.32L` 達 `72.10%`，顯著擊敗同權重二元（`+4.87 pp`，$p=0.0096$）與強制固定 `24L`（`+18.16 pp`，且 160 題計時每題快 `267.7 ms`），甚至追平固定 `28L`（少跑 `4.68` 層），其中 `24L/28L` 中間檔承接了約三分之一詞元，僅約 `10%` 詞元需動用 `32L`。
- **English Synopsis**: Demonstrate Hypothesis H3 via nested four-gear routing (`20/24/28/32L`): intermediate `24L/28L` gears absorb 29–36% of decode tokens, lifting accuracy by `+4.87 pp` over same-checkpoint binary skipping and `+18.16 pp` (`-267.7 ms/problem`) over forced `24L`, matching fixed `28L` while saving 4.68 layers.

### Spoken Script (Verbatim)
> Slide 10 upgrades binary skipping to **four nested gears**: 20, 24, 28, and 32 layers.
>
> *[Pointer cue: Point to the teal four-depth point above the fixed-depth curve]*  
> On the same 4B checkpoint across 534 problems, four-gear routing hits **72.10 percent** at 23.32 layers—beating same-weight binary by **plus 4.87 points** ($p = 0.0096$), beating forced 24 layers by **plus 18.16 points** while running **268 milliseconds faster**, and matching forced 28-layer accuracy with **4.68 fewer layers**. Intermediate 24- and 28-layer gears absorb roughly a third of tokens, leaving only 10 percent at full 32 layers and confirming Hypothesis H3.

---

## Slide 11 — Scaling to Qwen3.5-9B Across Math, Science & Coding (`6:50–7:25` · 35s · 76 words)

### 雙語梗概 / Bilingual Synopsis
- **中文梗概**：展示 `9B` 在 9,033 道跨領域基準上的泛化表現：單一鎖定閾值在 `HumanEval+` 淨勝 Static24 `+12.19 pp`、`SciBench` 淨勝 `+13.96 pp`、`GPQA-Diamond` 淨勝 `+17.67 pp`（保住 `89.2%` 全深性能）；`Dynamic-full` 在 4,337 題競賽數學高出 `Native32` `+1.15 pp`（CI `[-0.12, +2.35]`）、在 EvalPlus 僅差 1–3 題，而在單輪微調的理科面板較單路徑 `Native32` 低 `3.6–4.5 pp`。
- **English Synopsis**: Present 9B multi-domain generalization across 9,033 Math, Coding, and Science tasks—achieving `+12.19 pp` on HumanEval+ and `+17.67 pp` (`89.2%` retention) on GPQA-Diamond—while noting full-depth parity on Math (`+1.15 pp`, CI `[-0.12, +2.35]`) and EvalPlus alongside a `3.6–4.5 pp` 1-epoch gap on Science.

### Spoken Script (Verbatim)
> Slide 11 scales SkipLLM to **Qwen3.5-9B** across **9,033 multi-domain problems** at 4,096 context.
>
> *[Pointer cue: Scan across the six multi-domain benchmark groups]*  
> One locked threshold beats Static24 by **plus 12.2 points** on HumanEval+, **plus 14.0 points** on SciBench, and **plus 17.7 points** on **GPQA-Diamond**, retaining **89.2 percent** of full-depth accuracy. At full depth, Dynamic-full matches Native32 on competition math and EvalPlus, while trailing by 3.6 to 4.5 points on one-epoch science suites.

---

## Slide 12 — Systems Scale: E2E `gfx90a` vs. RTX 4090 Speed & Rollout Offload (`7:25–7:55` · 30s · 64 words)

### 雙語梗概 / Bilingual Synopsis
- **中文梗概**：聚焦支撐三尺度訓練與大規模資料合成的端到端系統加速：左圖以 `TorchTitan` 錨定單顆 MI250 GCD 對比 RTX 4090，經 `gfx90a` 調優將單 GCD 端到端吞吐從 4090 的 `70.4%` 拉升至 `94.5%–103.1%`，並使 `9B` 四卡 `4096` 上下文訓練提速 `2.06×`（`1,197 → 2,460 pos/s`）；右圖展示 `4B→9B→27B` 教師漏斗與五類本地硬體節點協同卸載，在本地集群合成了 `197.5k` 條核驗軌跡中的約 `99%`（僅約 `1.4k` 條程式碼/理科長尾樣本使用 API 兜底）並將採樣耗時砍半。
- **English Synopsis**: Highlight end-to-end systems speedups: anchored on `TorchTitan`, `gfx90a` tuning lifts a single MI250 GCD from `70.4%` to `94.5%–103.1%` of an RTX 4090 and doubles (`2.06×`) 9B 4,096-context DP4 training speed, while a `4B→9B→27B` cascade and five-tier local cluster offload halve rollout wall-time to synthesize ~99% of our 197.5k verified traces locally (with <0.8% API tail rescue).

### Spoken Script (Verbatim)
> Slide 12 highlights the end-to-end systems speed behind this scale.
>
> *[Pointer cue: Point to the left MI250 vs. 4090 bars, then the right offload diagram]*  
> Anchored on TorchTitan, our `gfx90a` tuning lifts a single MI250 GCD from 70 percent to **95 to 103 percent of an RTX 4090**, while **doubling** 9B 4,096-context DP4 speed to **2,460 positions per second**. Meanwhile, a `4B-to-27B` cascade and five-tier cluster offload cut rollout wall-time **in half**, synthesizing **99 percent** of our **197.5 thousand** verified traces on local GPUs with under one percent API tail rescue.

---

## Slide 13 — Regime Boundary I: `cap=512→1024` Falsifies Truncation Hypothesis (`7:55–8:32` · 37s · 84 words)

### 雙語梗概 / Bilingual Synopsis
- **中文梗概**：深入剖析 `9B` 二元跳層在超長奧賽題上的保留率衰減機理：左表顯示 `Online/Full` 保留率從 `MATH L1` 的 `93.2%` 單調降至 `307`-token `L5` 的 `56.4%`（首次分岔中位數在第 18 個詞元）；右表用剛完成的 4,337 題三臂 `cap=512 → 1,024` 控制續寫實驗一錘定音——放寬上限後 `Online` 對 `Static24` 的優勢穩守 `+8.05 pp`，但在 `513–1,024` 新收尾軌跡中 `Full` 的正確轉化率（`23.9%`）是二元 `Online`（`5.4%`）的 `4.4` 倍，直接證偽「512 長度截斷假說」，坐實跨 12 層累積狀態漂移並引出 `9B` 四檔路由。
- **English Synopsis**: Diagnose why binary `20↔32L` retention drops from `93.2%` on MATH L1 to `56.4%` on 307-token L5: our controlled three-arm `cap=512 → 1,024` continuation keeps `Online − Static24` at `+8.05 pp`, while `Full`'s `4.4×` higher answer precision on newly completed `513–1,024` traces (`23.9%` vs. `5.4%`) proves early 12-layer skip drift over token truncation.

### Spoken Script (Verbatim)
> Where are the limits? On Slide 13, 9B binary retention is **93.2 percent** on short MATH Level 1 items, but drops to **56.4 percent** on 300-token Level 5 proofs.
>
> *[Pointer cue: Point to the right cap=1024 continuation table]*  
> Regenerating all truncated 9B outputs to **1,024 tokens** keeps Online **plus 8.05 points** ahead of Static24. Yet among traces finishing between tokens 513 and 1,024, Full achieves **23.9 percent** precision versus **5.4 percent** for binary Online—proving ultra-long losses stem from early 12-layer skip drift rather than the 512 cap, and directly motivating 9B four-gear routing.

---

## Slide 14 — Regime Boundary II: Three Diagnostic Negative Controls (`8:32–9:02` · 30s · 70 words)

### 雙語梗概 / Bilingual Synopsis
- **中文梗概**：匯總三組界定方法物理邊界的負結果對照卡：① 無狀態共享 KV 事後改造使 `0.8B` 數學暴跌 `29 pp`（證明 GDN 狀態不可丟）；② `250M` 模型在 `5B` `FineWeb` 從頭預訓練於嚴格等 `26.00L` 下自然網頁 BPB 反差 `+0.0050`，但在局部難度集中的 `LAMBADA`/`ARC-Easy` 淨贏 `+1.03/+2.27 pp`（證明跳層需步驟熵異質性）；③ Gemma 跨週期跳過 Attention 雖單步快 `8%`，卻導致生成長度暴增 `3.06×`（證明必須對齊混合週期並同報整題耗時）。
- **English Synopsis**: Summarize three negative controls that bound SkipLLM's operating regime: stateless shared-KV collapse (`-29.0 pp`), worse equal-depth BPB (`+0.0050`) on uniform-entropy `FineWeb` prose versus gains on localized `LAMBADA`/`ARC-Easy`, and `3.06×` token-length explosion under cycle-mismatched sublayer skipping.

### Spoken Script (Verbatim)
> Slide 14 summarizes three negative controls defining our operating boundary.
>
> *[Pointer cue: Sweep across cards 1, 2, and 3]*  
> Stateless shared-KV retrofitting loses 29 points on math; a 250-million model pretrained on 5 billion FineWeb tokens gets slightly worse equal-depth perplexity on uniform web prose yet clear gains on LAMBADA and ARC-Easy; and skipping attention across hybrid cycles explodes token length three-fold. Thus, selective depth specifically rewards **cycle-aligned stateful models** on **heterogeneous reasoning chains**.

---

## Slide 15 — Conclusions, Limitations & Broader Impact (`9:02–9:35` · 33s · 74 words)

### 雙語梗概 / Bilingual Synopsis
- **中文梗概**：收束全篇：回扣 **H1–H3** 三項已驗證結論，坦誠交代高併發批處理需不規則分桶核、1-epoch `9B` 理科全深較單路徑低 `3.6–4.5 pp`、高難競賽集二元保留率為 `59.7%` 及跨硬體 BF16 配對要求，最後強調「單份常駐權重透過純量 $\tau$ 在線無級切換」——日常數學（`MATH L1–2`）、程式碼（`MBPP+`）與 `GPQA` 以減少約 `25%` 解碼執行層數保住 `85–93%` 全深準確率，遇奧賽長題即時切回 `32L` 全深——以及 `9B` 四檔下一步。
- **English Synopsis**: Conclude by synthesizing verified hypotheses H1–H3, noting batching, 1-epoch 9B STEM full-depth gaps (`3.6–4.5 pp`), and 9B competition retention (`59.7%` vs. `85–93%` on MATH L1–2/MBPP+/GPQA-D), and highlighting elastic single-checkpoint serving via $\tau$ (`~25%` fewer executed decode layers with instant `32L` fallback) plus ongoing 9B four-gear extensions.

### Spoken Script (Verbatim)
> Concluding on Slide 15: SkipLLM confirms hypotheses H1 through H3—delivering **1.30 to 1.32 times** end-to-end `batch=1` speedup and consistent equal-depth gains across 0.8B, 4B, and 9B scales with no math or coding capacity tax.
>
> *[Pointer cue: Point to the Elastic Single-Checkpoint diagram and Next Steps]*  
> While high-batch serving requires ragged kernels and Olympiad chains motivate 9B four-gear routing, SkipLLM turns **one checkpoint in VRAM** into an elastic frontier via $\tau$—cutting executed decode layers by 25 percent with 85 to 93 percent retention on routine math, MBPP+, and GPQA, while preserving instant 32-layer fallback for Olympiad proofs. Thank you!

---

## Appendix Slide — References（不計入 15 頁主投影片額度 / Unnumbered Reference Frame）

### 雙語梗概 / Bilingual Synopsis
- **中文梗概**：備查參考文獻與 `docs/report/evidence/manifest.json`（88 份 SHA256 校驗檔案）索引頁；口頭報告在 Slide 15 致謝後停留 2 秒展示畫面即可，無需朗讀。
- **English Synopsis**: Unnumbered bibliography and reproducibility ledger (`88` SHA256-verified JSON artifacts); display briefly for 2 seconds after thanking the audience without reading aloud.
