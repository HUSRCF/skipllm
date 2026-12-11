"""Generate high-DPI visual schematics and summary charts for the SkipLLM PowerPoint deck."""

import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Rectangle, Circle
import numpy as np

OUT = Path(__file__).resolve().parent / "assets"
EVIDENCE = Path(__file__).resolve().parent.parent / "evidence"
OUT.mkdir(parents=True, exist_ok=True)

NAVY = "#023878"
BLUE = "#023878"
TEAL = "#007F80"
AMBER = "#B86B14"
RED = "#C0392B"
SLATE = "#5C6B7D"
LIGHT = "#F4F7FA"
TEAL_BG = "#E6F4F4"
BLUE_BG = "#E8F0F8"
AMBER_BG = "#FDF3E6"
RED_BG = "#FDEDEC"
GRAY_BG = "#EEF1F5"
BORDER = "#CBD5E1"

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
    "axes.edgecolor": "#BCC6D2",
    "axes.linewidth": 0.9,
})


def rbox(ax, x, y, w, h, fc=LIGHT, ec=BLUE, lw=1.5, r=0.02, zorder=2):
    p = FancyBboxPatch(
        (x, y), w, h,
        boxstyle=f"round,pad=0.004,rounding_size={r}",
        facecolor=fc, edgecolor=ec, linewidth=lw, zorder=zorder,
    )
    ax.add_patch(p)
    return p


def arrow(ax, x1, y1, x2, y2, color=NAVY, lw=2.0, style="-|>", rad=0.0, ls="-", zorder=4):
    a = FancyArrowPatch(
        (x1, y1), (x2, y2),
        arrowstyle=style, mutation_scale=15,
        linewidth=lw, color=color, linestyle=ls,
        connectionstyle=f"arc3,rad={rad}", zorder=zorder,
    )
    ax.add_patch(a)
    return a


# ---------------------------------------------------------------------------
# 1. Slide 2: Motivation (Uneven CoT Token Demand + Hybrid State Collapse)
# ---------------------------------------------------------------------------
def make_motivation():
    fig, ax = plt.subplots(figsize=(8.2, 4.9), dpi=300)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    # Top panel: CoT Token Compute Demand Strip
    rbox(ax, 0.02, 0.54, 0.96, 0.43, fc="#FAFBFD", ec=BORDER, lw=1.2, r=0.025)
    ax.text(0.05, 0.91, "1. Uneven Token Difficulty in Chain-of-Thought Decoding",
            fontsize=12.5, fontweight="bold", color=BLUE, va="center")

    tokens = [
        ("0.30", 0.35, False), ("× 60", 0.42, False), ("=", 0.48, False),
        ("18", 0.92, True), ("min", 0.25, False), ("× 60 =", 0.40, False),
        ("1080", 0.95, True), ("sec", 0.22, False), ("####", 0.16, False),
        ("1080", 0.14, False),
    ]
    x0 = 0.055
    bw = 0.078
    gap = 0.012
    base_y = 0.63
    max_h = 0.20
    for idx, (tok, val, hard) in enumerate(tokens):
        x = x0 + idx * (bw + gap)
        h = val * max_h
        fc = TEAL if hard else "#CBD5E1"
        ec = "#005A5B" if hard else "#94A3B8"
        rbox(ax, x, base_y, bw, h, fc=fc, ec=ec, lw=1.2, r=0.008)
        ax.text(x + bw / 2, base_y - 0.045, tok, fontsize=9, fontweight="bold" if hard else "normal",
                color=TEAL if hard else SLATE, ha="center", va="center")
    ax.text(0.18, 0.855, "~30% Hard Evaluations (New RHS / Branch)", fontsize=9.3,
            fontweight="bold", color=TEAL)
    ax.text(0.695, 0.735, "~70% Boilerplate & Copy", fontsize=9.3,
            fontweight="bold", color=SLATE)

    # Bottom-left: Qwen3.5 4-Layer Hybrid Cycle
    rbox(ax, 0.02, 0.03, 0.54, 0.46, fc=BLUE_BG, ec=BLUE, lw=1.4, r=0.025)
    ax.text(0.05, 0.435, "2. Qwen3.5 Hybrid 4-Layer Cycle (×8 = 32L)",
            fontsize=11.5, fontweight="bold", color=NAVY, va="center")
    layers = [
        ("GDN 1", "Conv4 + S_t", "#D6EAF8", BLUE),
        ("GDN 2", "Conv4 + S_t", "#D6EAF8", BLUE),
        ("GDN 3", "Conv4 + S_t", "#D6EAF8", BLUE),
        ("Full-Attn", "Exact KV", "#D1F2EB", TEAL),
    ]
    row_x, row_width, row_height = 0.062, 0.456, 0.052
    for index, (layer, state, fill, border) in enumerate(layers):
        row_center = 0.36 - index * 0.073
        rbox(ax, row_x, row_center - row_height / 2, row_width, row_height,
             fc=fill, ec=border, lw=1.1, r=0.008)
        ax.text(row_x + 0.022, row_center, layer, fontsize=8.8, fontweight="bold",
                color=NAVY, va="center")
        ax.text(row_x + row_width - 0.022, row_center, state, fontsize=8.3,
                color=NAVY, ha="right", va="center")
    ax.text(0.29, 0.075, "Recurrent matrix S_t + 4-tap conv evolve every step",
            fontsize=8.8, color=NAVY, ha="center", style="italic")

    # Bottom-right: Stateless Shared-KV Collapse Bar
    rbox(ax, 0.59, 0.03, 0.39, 0.46, fc=RED_BG, ec=RED, lw=1.4, r=0.025)
    ax.text(0.785, 0.435, "Stateless Shared-KV Pilot",
            fontsize=11.5, fontweight="bold", color=RED, ha="center", va="center")
    # Two bars
    rbox(ax, 0.65, 0.13, 0.09, 0.22, fc=BLUE, ec=NAVY, lw=1.2, r=0.01)
    ax.text(0.695, 0.375, "36.0%", fontsize=11, fontweight="bold", color=BLUE, ha="center")
    ax.text(0.695, 0.085, "Native\n0.8B", fontsize=8.5, color=NAVY, ha="center", va="center")

    rbox(ax, 0.83, 0.13, 0.09, 0.045, fc=RED, ec="#922B21", lw=1.2, r=0.01)
    ax.text(0.875, 0.205, "7.0%", fontsize=11, fontweight="bold", color=RED, ha="center")
    ax.text(0.875, 0.085, "Shared-KV\nRetrofit", fontsize=8.5, color=RED, ha="center", va="center")

    arrow(ax, 0.75, 0.28, 0.82, 0.19, color=RED, lw=2.2)
    ax.text(0.79, 0.30, "-29 pp!", fontsize=10.5, fontweight="bold", color=RED, ha="center")

    fig.tight_layout(pad=0.1)
    fig.savefig(OUT / "fig_motivation_hybrid.png", dpi=300)
    plt.close(fig)


# ---------------------------------------------------------------------------
# 2. Slide 4: Architecture Schematic (State-Frozen Middle Bypass & 4-Gear)
# ---------------------------------------------------------------------------
def make_arch_multigear():
    fig, ax = plt.subplots(figsize=(12.2, 4.5), dpi=300)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    # Left-to-right flow
    # Prefill context above the decode flow
    ax.text(0.04, 0.885, "Prefill (Prompt):", fontsize=10.5, fontweight="bold", color=BLUE, va="center")
    ax.text(0.18, 0.885, "Execute all 32 layers once  →  Initialize every GDN state S_0, Conv4 window, and Full-Attention KV cache.",
            fontsize=10, color=NAVY, va="center")

    # Decode flow boxes
    # Token input
    rbox(ax, 0.02, 0.34, 0.09, 0.26, fc=GRAY_BG, ec=SLATE, lw=1.4, r=0.02)
    ax.text(0.065, 0.47, "Token x_i\nGlobal\nPos p_i", fontsize=10, fontweight="bold",
            color=NAVY, ha="center", va="center")

    arrow(ax, 0.112, 0.47, 0.145, 0.47, color=NAVY, lw=2.0)

    # Permanent Writer
    rbox(ax, 0.148, 0.28, 0.15, 0.38, fc=BLUE_BG, ec=BLUE, lw=1.8, r=0.025)
    ax.text(0.223, 0.53, "Permanent\nWriter", fontsize=11.5, fontweight="bold", color=BLUE, ha="center", va="center")
    ax.text(0.223, 0.37, "L1–L16 (4 cycles)\nAlways updates\nS_i, Conv4, KV", fontsize=8.8, color=NAVY, ha="center", va="center")

    arrow(ax, 0.30, 0.47, 0.335, 0.47, color=NAVY, lw=2.0)

    # Router diamond/circle card
    rbox(ax, 0.338, 0.33, 0.12, 0.28, fc=AMBER_BG, ec=AMBER, lw=1.8, r=0.025)
    ax.text(0.398, 0.51, "Prior Router", fontsize=10.5, fontweight="bold", color=AMBER, ha="center", va="center")
    ax.text(0.398, 0.40, "1-Linear / MLP\ns_i vs. τ*", fontsize=9, color=NAVY, ha="center", va="center")

    # Upper branch: State-Frozen Bypass (20L)
    arrow(ax, 0.46, 0.55, 0.505, 0.68, color=TEAL, lw=2.2, rad=-0.12)
    rbox(ax, 0.51, 0.58, 0.28, 0.19, fc=TEAL_BG, ec=TEAL, lw=1.8, r=0.025)
    ax.text(0.65, 0.71, "Shallow Skip (~70% tokens → 20L)", fontsize=10.2, fontweight="bold", color=TEAL, ha="center", va="center")
    ax.text(0.65, 0.625, "Freeze Middle S_i = S_{i-1} & Conv4  |  Omit Middle KV", fontsize=8.8, color=NAVY, ha="center", va="center")

    # Lower branch: Nested 3x 4-Layer Middle Gears (24L / 28L / 32L)
    arrow(ax, 0.46, 0.39, 0.505, 0.26, color=BLUE, lw=2.2, rad=0.12)
    rbox(ax, 0.51, 0.08, 0.28, 0.41, fc="#F8FAFC", ec=BLUE, lw=1.6, r=0.025)
    ax.text(0.65, 0.44, "Nested Middle Gears (~30% → RoPE at p_i)", fontsize=9.8, fontweight="bold", color=BLUE, ha="center", va="center")

    gears = [
        ("Block 1\nL17–20\n(24L Gear)", "#D6EAF8", BLUE),
        ("Block 2\nL21–24\n(28L Gear)", "#AED6F1", BLUE),
        ("Block 3\nL25–28\n(32L Full)", "#85C1E9", NAVY),
    ]
    for gi, (glbl, gfc, gec) in enumerate(gears):
        gx = 0.525 + gi * 0.088
        rbox(ax, gx, 0.12, 0.080, 0.26, fc=gfc, ec=gec, lw=1.3, r=0.015)
        ax.text(gx + 0.040, 0.25, glbl, fontsize=8.2, fontweight="bold", color=NAVY, ha="center", va="center")

    # Merge into Permanent Tail
    arrow(ax, 0.795, 0.67, 0.835, 0.53, color=TEAL, lw=2.0, rad=-0.1)
    arrow(ax, 0.795, 0.26, 0.835, 0.41, color=BLUE, lw=2.0, rad=0.1)

    rbox(ax, 0.84, 0.28, 0.14, 0.38, fc=BLUE_BG, ec=BLUE, lw=1.8, r=0.025)
    ax.text(0.91, 0.53, "Permanent\nTail", fontsize=11.5, fontweight="bold", color=BLUE, ha="center", va="center")
    ax.text(0.91, 0.37, "L29–L32 + Head\nRoPE at true p_i\n1-Pass Logits", fontsize=8.8, color=NAVY, ha="center", va="center")

    fig.tight_layout(pad=0.1)
    fig.savefig(OUT / "fig_arch_multigear.png", dpi=300)
    plt.close(fig)


# ---------------------------------------------------------------------------
# 3. Slide 5: Training Schematic (Sample-Isolated Gather-Scatter & Top-64 KL)
# ---------------------------------------------------------------------------
def make_gather_scatter():
    fig, ax = plt.subplots(figsize=(12.2, 4.4), dpi=300)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    # Left half: Gather-Scatter
    ax.text(0.04, 0.89, "A. Parallel Sample-Isolated Gather–Scatter (No Token Loops)",
            fontsize=11.5, fontweight="bold", color=BLUE, va="center")

    # Sequence slots
    slots = [("P1", BLUE, True), ("P2", BLUE, True), ("R1", SLATE, False),
             ("R2", TEAL, True), ("R3", SLATE, False), ("|", RED, False),
             ("P1'", BLUE, True), ("R1'", TEAL, True), ("R2'", SLATE, False)]
    ax.text(0.04, 0.76, "Writer Output:", fontsize=9.2, fontweight="bold", color=NAVY, va="center")
    for i, (lbl, col, active) in enumerate(slots):
        sx = 0.17 + i * 0.038
        if lbl == "|":
            ax.plot([sx + 0.015, sx + 0.015], [0.70, 0.82], color=RED, lw=2.2, ls="--")
            ax.text(sx + 0.015, 0.835, "Sample\nWall", fontsize=6.8, color=RED, ha="center")
            continue
        fc = "#D6EAF8" if col == BLUE else (TEAL_BG if active else GRAY_BG)
        rbox(ax, sx, 0.71, 0.033, 0.10, fc=fc, ec=col, lw=1.3, r=0.006)
        ax.text(sx + 0.0165, 0.76, lbl, fontsize=7.8, fontweight="bold", color=NAVY, ha="center", va="center")

    # Gather arrow
    arrow(ax, 0.33, 0.69, 0.33, 0.56, color=TEAL, lw=2.0)
    ax.text(0.345, 0.625, "Gather active + RoPE p_i", fontsize=8.6, fontweight="bold", color=TEAL, va="center")

    # Compact packed middle
    rbox(ax, 0.125, 0.39, 0.395, 0.15, fc=TEAL_BG, ec=TEAL, lw=1.6, r=0.02)
    ax.text(0.322, 0.49, "Compact Middle Span [P1, P2, R2 || P1', R1']", fontsize=9.3, fontweight="bold", color=NAVY, ha="center", va="center")
    ax.text(0.322, 0.425, "Isolated per-sample GDN S_t, Conv4 & Varlen FlashAttn", fontsize=8.2, color=TEAL, ha="center", va="center")

    # Scatter arrow + Skip bypass arrow
    arrow(ax, 0.33, 0.38, 0.33, 0.25, color=BLUE, lw=2.0)
    arrow(ax, 0.14, 0.71, 0.14, 0.24, color=SLATE, lw=1.6, ls="--")
    ax.text(0.072, 0.46, "Skipped\nR1, R3, R2'\n(identity)", fontsize=7.8, color=SLATE, ha="center", va="center")

    rbox(ax, 0.125, 0.11, 0.395, 0.13, fc=BLUE_BG, ec=BLUE, lw=1.6, r=0.02)
    ax.text(0.322, 0.175, "Scatter active and skipped tokens into the Tail",
            fontsize=9.1, fontweight="bold", color=BLUE, ha="center", va="center")

    # Right half: Self-Distillation & 2-Stage Seam Warmup
    ax.axvline(0.555, ymin=0.11, ymax=0.90, color=BORDER, lw=0.8)
    ax.text(0.59, 0.89, "B. Label-Free Self-Distillation & Seam Warmup",
            fontsize=11.5, fontweight="bold", color=BLUE, va="center")

    # 3-path boxes
    paths = [("Full Path (32L)\nTeacher sg[p_deep]", BLUE_BG, BLUE, 0.72),
             ("Interleaved Path\n0.50 CE + 0.20 KL", TEAL_BG, TEAL, 0.53),
             ("Short Path (20L)\nTop-64 + Tail KL Δ_i", AMBER_BG, AMBER, 0.34)]
    for plbl, pfc, pec, py in paths:
        rbox(ax, 0.59, py, 0.21, 0.13, fc=pfc, ec=pec, lw=1.5, r=0.018)
        ax.text(0.695, py + 0.065, plbl, fontsize=8.5, fontweight="bold", color=NAVY, ha="center", va="center")

    # KL supervision arrows to Router Target box
    rbox(ax, 0.835, 0.44, 0.13, 0.28, fc=AMBER_BG, ec=AMBER, lw=1.6, r=0.02)
    ax.text(0.90, 0.58, "Top-30%\nKL Quantile\n→ Router\nBCE Target", fontsize=8.6, fontweight="bold", color=AMBER, ha="center", va="center")
    arrow(ax, 0.805, 0.77, 0.835, 0.64, color=BLUE, lw=1.6)
    arrow(ax, 0.805, 0.41, 0.835, 0.51, color=AMBER, lw=1.6)

    # Bottom 2-stage warmup timeline
    rbox(ax, 0.59, 0.11, 0.16, 0.15, fc=GRAY_BG, ec=SLATE, lw=1.3, r=0.015)
    ax.text(0.67, 0.185, "Stage 1 Warmup\nFreeze Writer+Head\nWarm Seam & Router", fontsize=8.0, fontweight="bold", color=NAVY, ha="center", va="center")
    arrow(ax, 0.755, 0.185, 0.785, 0.185, color=NAVY, lw=1.8)
    rbox(ax, 0.79, 0.11, 0.175, 0.15, fc=TEAL_BG, ec=TEAL, lw=1.5, r=0.015)
    ax.text(0.877, 0.185, "Stage 2 Joint SFT\nUnfreeze All + Replay\n(Avoids -6.5 pp shock)", fontsize=8.0, fontweight="bold", color=TEAL, ha="center", va="center")

    fig.tight_layout(pad=0.1)
    fig.savefig(OUT / "fig_gather_scatter.png", dpi=300)
    plt.close(fig)


# ---------------------------------------------------------------------------
# 4. Slide 6: Data Scaling Funnel & Four-Arm Protocol Schematic
# ---------------------------------------------------------------------------
def make_data_four_arm():
    fig, ax = plt.subplots(figsize=(12.2, 4.4), dpi=300)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    # Left: Data Scaling Bars / Funnel
    ax.text(0.04, 0.89, "Decontaminated CoT Data Scaling (Zero Benchmark Overlap)",
            fontsize=11.3, fontweight="bold", color=BLUE, va="center")

    gens = [
        ("v2 Core", 15.8, "15.8k Math (cap=384)", "#B0C4DE"),
        ("v3 Sealed", 63.0, "63.0k Math (114k traces)", "#7FB3D5"),
        ("v4 Audited", 86.6, "86.6k Math (cap=448)", BLUE),
        ("9B 3-Domain", 125.4, "125.4k (197.5k traces)", TEAL),
    ]
    for idx, (name, val, desc, col) in enumerate(gens):
        y = 0.70 - idx * 0.155
        w = (val / 135.0) * 0.175
        ax.text(0.038, y + 0.04, name, fontsize=9.2, fontweight="bold", color=NAVY, va="center")
        rbox(ax, 0.165, y, w, 0.082, fc=col, ec=NAVY, lw=1.1, r=0.01)
        ax.text(0.178 + w, y + 0.04, desc, fontsize=8.6, fontweight="bold", color=col if col in (BLUE, TEAL) else NAVY, va="center")

    ax.text(0.04, 0.14, "Compact prompts reduced truncation from 76% to 18%",
            fontsize=8.8, color=TEAL, va="center")

    # Right: Four-Arm Paired Control Visual
    ax.axvline(0.55, ymin=0.12, ymax=0.90, color=BORDER, lw=0.8)
    ax.text(0.585, 0.89, "Matched-Stream Four-Arm Paired Control",
            fontsize=11.3, fontweight="bold", color=BLUE, va="center")

    arms = [
        ("Native (24L / 32L)", "Single-path SFT at full depth", BLUE),
        ("Dynamic-full (24L / 32L)", "Dynamic checkpoint with every token routed deep", BLUE),
        ("Static (18L / 24L)", "Fixed-depth model with the middle layers pruned", AMBER),
        ("Dynamic-online (~17.6 / 23.7L)", "One-pass routing with the threshold locked on validation", TEAL),
    ]
    for idx, (title, description, color) in enumerate(arms):
        y = 0.75 - idx * 0.17
        ax.text(0.585, y, title, fontsize=10.3, fontweight="bold", color=color, va="center")
        ax.text(0.585, y - 0.065, description, fontsize=8.8, color=NAVY, va="center")

    fig.tight_layout(pad=0.1)
    fig.savefig(OUT / "fig_data_four_arm.png", dpi=300)
    plt.close(fig)


# ---------------------------------------------------------------------------
# 5. Slide 7 Right: Sealed 6,101-Item v3 Eight-Arm Bar Chart
# ---------------------------------------------------------------------------
def make_v3_bars():
    v3 = json.loads((EVIDENCE / "v3-test-unified.json").read_text(encoding="utf-8"))
    s08 = v3["scales"]["08b"]["arms"]
    s4b = v3["scales"]["4b"]["arms"]

    fig, ax = plt.subplots(figsize=(5.4, 4.3), dpi=300)
    groups = ["Qwen3.5-0.8B\n(~17.6L vs 24L)", "Qwen3.5-4B\n(~23.7L vs 32L)"]
    static = [s08["static18"]["new_acc"] * 100, s4b["static24"]["new_acc"] * 100]
    online = [s08["dynamic-online"]["new_acc"] * 100, s4b["dynamic-online"]["new_acc"] * 100]
    dyn_full = [s08["dynamic-full"]["new_acc"] * 100, s4b["dynamic-full"]["new_acc"] * 100]
    native = [s08["native24"]["new_acc"] * 100, s4b["native32"]["new_acc"] * 100]

    x = np.arange(len(groups))
    w = 0.18
    b1 = ax.bar(x - 1.5 * w, static, w, label="Static (18L / 24L)", color=AMBER, edgecolor="#152536", linewidth=0.8)
    b2 = ax.bar(x - 0.5 * w, online, w, label="SkipLLM Online", color=TEAL, edgecolor="#152536", linewidth=0.8)
    b3 = ax.bar(x + 0.5 * w, dyn_full, w, label="Dynamic-full", color=BLUE, edgecolor="#152536", linewidth=0.8)
    b4 = ax.bar(x + 1.5 * w, native, w, label="Single-Path Native", color="#94A3B8", edgecolor="#152536", linewidth=0.8)

    for bars, bold in [(b1, False), (b2, True), (b3, False), (b4, False)]:
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 1.1, f"{h:.2f}%",
                    ha="center", va="bottom", fontsize=7.6,
                    fontweight="bold" if bold else "normal",
                    color=TEAL if bold else "#152536")

    # Gain annotations
    ax.annotate("+6.33 pp", xy=(-0.5 * w, online[0] + 4.8), xytext=(-0.25, 53),
                fontsize=9.5, fontweight="bold", color=TEAL,
                arrowprops=dict(arrowstyle="->", color=TEAL, lw=1.5))
    ax.annotate("+11.05 pp\n(+674 items)", xy=(1 - 0.5 * w, online[1] + 4.8), xytext=(1 - 1.68 * w, 78.5),
                fontsize=9.0, fontweight="bold", color=TEAL,
                arrowprops=dict(arrowstyle="->", color=TEAL, lw=1.5))

    ax.set_ylim(0, 91)
    ax.set_xticks(x)
    ax.set_xticklabels(groups, fontsize=10, fontweight="bold", color=NAVY)
    ax.set_ylabel("Sealed 6,101-Item Accuracy (%)", fontsize=10, fontweight="bold", color=NAVY)
    ax.set_title("Sealed v3 Final Test (N = 6,101)", fontsize=11.5, fontweight="bold", color=BLUE, pad=8)
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(loc="upper left", fontsize=8.0, frameon=True, facecolor="white")

    fig.tight_layout()
    fig.savefig(OUT / "fig_v3_bars.png", dpi=300)
    plt.close(fig)


# ---------------------------------------------------------------------------
# 6. Slide 9 Left: 5-Arm Counterfactual Routing Chart (Same 4B Ckpt @ 23.65L)
# ---------------------------------------------------------------------------
def make_5arm_routing():
    rc = json.loads((EVIDENCE / "v3-routing-controls.json").read_text(encoding="utf-8"))["scales"]["4b"]["policies"]
    fig, ax = plt.subplots(figsize=(5.5, 4.1), dpi=300)
    policies = [
        "Position Front-Loaded",
        "Uniform Random Quota",
        "Periodic Bresenham",
        "Digit-Literal Heuristic",
        "Learned Prior Router",
    ]
    acc_4b = [
        rc["position_front_loaded"]["slices"]["all_534"]["accuracy"] * 100,
        rc["uniform_random"]["slices"]["all_534"]["accuracy"] * 100,
        rc["periodic_bresenham"]["slices"]["all_534"]["accuracy"] * 100,
        rc["digit_literal_rule"]["slices"]["all_534"]["accuracy"] * 100,
        rc["learned_prior_router"]["slices"]["all_534"]["accuracy"] * 100,
    ]
    colors = ["#CBD5E1", "#CBD5E1", "#B0C4DE", AMBER, TEAL]

    y = np.arange(len(policies))
    bars = ax.barh(y, acc_4b, height=0.56, color=colors, edgecolor=NAVY, linewidth=0.9)
    for idx, bar in enumerate(bars):
        w = bar.get_width()
        ax.text(w + 0.9, bar.get_y() + bar.get_height() / 2, f"{w:.1f}%",
                va="center", fontsize=9.5,
                fontweight="bold" if idx >= 3 else "normal",
                color=TEAL if idx == 4 else (AMBER if idx == 3 else NAVY))

    ax.text(57.8, 0.12, "Beats Digit Rule\nby +8.61 pp!",
            fontsize=9.0, fontweight="bold", color=TEAL,
            bbox=dict(boxstyle="round,pad=0.35", fc=TEAL_BG, ec=TEAL, lw=1.2))

    ax.set_xlim(35, 78)
    ax.set_yticks(y)
    ax.set_yticklabels(policies, fontsize=9.2, fontweight="bold", color=NAVY)
    ax.set_xlabel("4B Accuracy (%) at ~23.6L on Identical Checkpoint", fontsize=9.3, fontweight="bold", color=NAVY)
    ax.set_title("5-Arm Routing Falsification (N = 534)", fontsize=11, fontweight="bold", color=BLUE, pad=8)
    ax.grid(axis="x", linestyle="--", alpha=0.35)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    fig.tight_layout()
    fig.savefig(OUT / "fig_5arm_routing.png", dpi=300)
    plt.close(fig)


# ---------------------------------------------------------------------------
# 7. Slide 10 Right: Four-Gear Token Allocation Stacked Horizontal Bars
# ---------------------------------------------------------------------------
def make_multigear_mix():
    fig, ax = plt.subplots(figsize=(5.6, 3.2), dpi=300)
    roles = [
        "Copied Final Answer\n(#### line)",
        "All Decode Tokens\n(Pilot 400)",
        "First RHS Result\n(New Arithmetic)",
    ]
    g20 = np.array([94.51, 53.42, 40.96])
    g24 = np.array([1.37, 18.56, 10.01])
    g28 = np.array([3.09, 17.35, 18.09])
    g32 = np.array([1.03, 10.67, 30.94])

    y = np.arange(len(roles))
    h = 0.52
    ax.barh(y, g20, h, label="20L Skip", color="#CBD5E1", edgecolor=NAVY, lw=0.7)
    ax.barh(y, g24, h, left=g20, label="24L Gear", color="#85C1E9", edgecolor=NAVY, lw=0.7)
    ax.barh(y, g28, h, left=g20 + g24, label="28L Gear", color=BLUE, edgecolor=NAVY, lw=0.7)
    ax.barh(y, g32, h, left=g20 + g24 + g28, label="32L Full", color=TEAL, edgecolor=NAVY, lw=0.7)

    for i in range(len(roles)):
        if g20[i] > 12:
            ax.text(g20[i] / 2, y[i], f"{g20[i]:.1f}%", ha="center", va="center", fontsize=8.5, fontweight="bold", color=NAVY)
        mid = g24[i] + g28[i]
        if mid > 15:
            left, right = g20[i], g20[i] + mid
            rail = y[i] + h / 2 + 0.09
            ax.plot([left, left, right, right], [rail - 0.04, rail, rail, rail - 0.04],
                    color=NAVY, lw=0.8)
            ax.text((left + right) / 2, rail + 0.03, f"{mid:.1f}% (24+28L)", ha="center", va="bottom",
                    fontsize=8.0, fontweight="bold", color=NAVY)
        if g32[i] > 9:
            ax.text(g20[i] + mid + g32[i] / 2, y[i], f"{g32[i]:.1f}%", ha="center", va="center", fontsize=8.2, fontweight="bold", color="white")

    ax.set_xlim(0, 100)
    ax.set_ylim(-0.42, 2.62)
    ax.set_yticks(y)
    ax.set_yticklabels(roles, fontsize=8.8, fontweight="bold", color=NAVY)
    ax.set_xlabel("Token Share Across Four Gears (%)", fontsize=9.2, fontweight="bold", color=NAVY)
    ax.set_title("Where Four Gears Spend Compute", fontsize=10.8, fontweight="bold", color=BLUE, pad=6)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=4, fontsize=8.0, frameon=False)

    fig.tight_layout()
    fig.savefig(OUT / "fig_multigear_mix.png", dpi=300)
    plt.close(fig)


# ---------------------------------------------------------------------------
# 8. Slide 11: 9B Multi-Domain Grouped Bar Chart (9,033 Items)
# ---------------------------------------------------------------------------
def make_9b_multidomain():
    fig, ax = plt.subplots(figsize=(11.8, 3.85), dpi=300)
    tasks = [
        "Math Comp.\n(N=4,337)",
        "MATH-500\n(N=500)",
        "HumanEval+\n(N=164)",
        "MBPP+\n(N=378)",
        "SciBench\n(N=580)",
        "GPQA-Diamond\n(N=198)",
    ]
    static24 = [17.11, 41.40, 51.22, 52.65, 16.90, 19.70]
    online = [25.02, 56.20, 63.41, 59.52, 30.86, 37.37]
    dyn_full = [41.87, 73.40, 79.88, 69.05, 50.17, 41.92]
    gains = ["+7.9 pp", "+14.8 pp", "+12.2 pp", "+6.9 pp", "+14.0 pp", "+17.7 pp"]

    x = np.arange(len(tasks))
    w = 0.24
    b1 = ax.bar(x - w, static24, w, label="Static24 (24.0L)", color=AMBER, edgecolor=NAVY, lw=0.8)
    b2 = ax.bar(x, online, w, label="SkipLLM Online (~24.1L, 1.304× E2E · 1.332×/tok)", color=TEAL, edgecolor=NAVY, lw=0.8)
    b3 = ax.bar(x + w, dyn_full, w, label="Dynamic-full (32.0L)", color=BLUE, edgecolor=NAVY, lw=0.8)

    for idx in range(len(tasks)):
        ax.text(x[idx] - w, static24[idx] + 1.1, f"{static24[idx]:.1f}", ha="center", va="bottom", fontsize=8.0, color=NAVY)
        ax.text(x[idx], online[idx] + 1.2, f"{online[idx]:.1f}", ha="center", va="bottom",
                fontsize=8.3, fontweight="bold", color=TEAL)
        ax.text(x[idx] + w, dyn_full[idx] + 1.1, f"{dyn_full[idx]:.1f}", ha="center", va="bottom", fontsize=8.0, color=BLUE)

    ax.set_ylim(0, 92)
    ax.set_xticks(x)
    ax.set_xticklabels([f"{task}\n{gain}" for task, gain in zip(tasks, gains)],
                      fontsize=9.8, fontweight="bold", color=NAVY)
    ax.set_xlabel("Gains shown for SkipLLM Online versus Static24", fontsize=9, color=SLATE, labelpad=6)
    ax.set_ylabel("Accuracy / Pass@1 (%)", fontsize=10, fontweight="bold", color=NAVY)
    ax.set_title("Qwen3.5-9B Multi-Domain Transfer under One Locked Threshold (τ* = 2.46875)",
                 fontsize=11.5, fontweight="bold", color=BLUE, pad=8)
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(loc="upper right", fontsize=9.0, frameon=True, facecolor="white")

    fig.tight_layout()
    fig.savefig(OUT / "fig_9b_multidomain.png", dpi=300)
    plt.close(fig)


# ---------------------------------------------------------------------------
# 9. Slide 12: Systems Scale (E2E gfx90a vs RTX 4090 + Multi-Tier Offload)
# ---------------------------------------------------------------------------
def make_systems_offload():
    fig, ax = plt.subplots(figsize=(12.2, 4.45), dpi=300)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    # Single-GCD throughput and 9B DP4
    ax.text(0.04, 0.90, "E2E Training Speed: Single MI250 GCD vs. RTX 4090",
            fontsize=11.2, fontweight="bold", color=BLUE, va="center")

    # Reference 100% RTX 4090 dashed line
    x_base = 0.165
    scale = 0.145  # 100% = 0.145 width
    ax.plot([x_base + scale, x_base + scale], [0.40, 0.825], color=RED, lw=1.6, ls="--", zorder=3)
    ax.text(x_base + scale, 0.842, "RTX 4090 = 100%", fontsize=8.2, fontweight="bold", color=RED, ha="center")

    rows = [
        ("TorchTitan 26L", 0.704, 0.783, "70→78.3% (55.5k/s)", BLUE),
        ("Native 21↔36L", 0.719, 0.945, "94.5% (46.8k/s)", TEAL),
        ("0.8B Distill", 0.783, 1.031, "103.1% (1.64× E2E)", TEAL),
    ]
    for idx, (lbl, untuned, tuned, tag, col) in enumerate(rows):
        y = 0.72 - idx * 0.14
        ax.text(0.032, y + 0.034, lbl, fontsize=9.0, fontweight="bold", color=NAVY, va="center")
        rbox(ax, x_base, y, untuned * scale, 0.066, fc="#CBD5E1", ec="#94A3B8", lw=0.9, r=0.008)
        rbox(ax, x_base, y, tuned * scale, 0.066, fc=col, ec=NAVY, lw=1.1, r=0.008)
        ax.text(x_base + tuned * scale + 0.010, y + 0.033, tag, fontsize=8.1, fontweight="bold", color=col, va="center")

    # 9B DP4 at context 4096
    ax.text(0.050, 0.275, "Qwen3.5-9B 3-Path DP4 (context = 4,096)", fontsize=9.5, fontweight="bold", color=NAVY, va="center")
    rbox(ax, 0.050, 0.18, 0.105, 0.05, fc="#94A3B8", ec=NAVY, lw=0.8, r=0.008)
    ax.text(0.165, 0.205, "1,197 pos/s (Untuned)", fontsize=8.1, color=SLATE, va="center")
    rbox(ax, 0.050, 0.11, 0.215, 0.055, fc=BLUE, ec=NAVY, lw=1.1, r=0.008)
    ax.text(0.275, 0.137, "2,460 pos/s (2.06× E2E)", fontsize=8.6, fontweight="bold", color=BLUE, va="center")

    # Multi-tier rollout and evaluation offload
    ax.axvline(0.515, ymin=0.10, ymax=0.92, color=BORDER, lw=0.8)
    ax.text(0.55, 0.90, "Multi-Tier Rollout & Eval Offload (~99% Local GPU)",
            fontsize=11.0, fontweight="bold", color=BLUE, va="center")

    # Tier 1: Teacher Cascade
    rbox(ax, 0.55, 0.64, 0.41, 0.20, fc=AMBER_BG, ec=AMBER, lw=1.5, r=0.02)
    ax.text(0.755, 0.79, "Model Cascade:  4B  →  9B  →  27B", fontsize=10.0, fontweight="bold", color=AMBER, ha="center", va="center")
    ax.text(0.755, 0.70, "Compact prompt: 76% → 18% trunc  |  4B absorbs 42.8% (-50% 27B load)",
            fontsize=8.4, fontweight="bold", color=NAVY, ha="center", va="center")

    arrow(ax, 0.755, 0.635, 0.755, 0.56, color=NAVY, lw=2.0)

    # Tier 2: 5-Node Cluster Offload
    nodes = [
        ("8× RTX 4090\nCUDA Primary", BLUE_BG, BLUE),
        ("8× MI250 GCD\n~2× Co-Sample", TEAL_BG, TEAL),
        ("Dual W7900 +\nR9700 + AI Max", GRAY_BG, SLATE),
    ]
    for ni, (nlbl, nfc, nec) in enumerate(nodes):
        nx = 0.55 + ni * 0.14
        rbox(ax, nx, 0.34, 0.13, 0.21, fc=nfc, ec=nec, lw=1.4, r=0.018)
        ax.text(nx + 0.065, 0.445, nlbl, fontsize=8.2, fontweight="bold", color=NAVY, ha="center", va="center")

    arrow(ax, 0.755, 0.335, 0.755, 0.26, color=TEAL, lw=2.0)

    # Aggregate rollout yield
    ax.text(0.755, 0.19, "125,369 Verified Problems  /  197,500 Traces", fontsize=10.2, fontweight="bold", color=TEAL, ha="center", va="center")
    ax.text(0.755, 0.12, "Math + Sci + Code  (~99% local GPUs + ~1.4k API tail rescue)", fontsize=8.1, color=NAVY, ha="center", va="center")

    fig.tight_layout(pad=0.1)
    fig.savefig(OUT / "fig_systems_offload.png", dpi=300)
    plt.close(fig)


# ---------------------------------------------------------------------------
# 10. Slide 13: Regime Boundary I (Length Decay Curve + cap=1024 Precision)
# ---------------------------------------------------------------------------
def make_cap1024_decay():
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.8, 4.1), dpi=300)

    # Left: 9B Retention vs MATH Level 1-5
    levels = ["L1\n(115t)", "L2\n(161t)", "L3\n(197t)", "L4\n(248t)", "L5\n(307t)"]
    retain = [93.2, 84.6, 78.1, 71.9, 56.4]
    x = np.arange(len(levels))
    ax1.plot(x, retain, marker="o", markersize=8, lw=2.6, color=BLUE)
    ax1.fill_between(x, retain, 45, color=BLUE, alpha=0.10)
    for xi, yi in zip(x[:-1], retain[:-1]):
        ax1.text(xi, yi + 2.0, f"{yi:.1f}%", ha="center", fontsize=9.2, fontweight="bold",
                 color=TEAL if yi > 80 else NAVY)
    ax1.annotate(f"{retain[-1]:.1f}%", xy=(x[-1], retain[-1]), xytext=(0, -7),
                 textcoords="offset points", ha="center", va="top", fontsize=9.2,
                 fontweight="bold", color=AMBER)
    ax1.set_ylim(45, 103)
    ax1.set_xticks(x)
    ax1.set_xticklabels(levels, fontsize=9.2, fontweight="bold", color=NAVY)
    ax1.set_ylabel("Online / Full Retention (%)", fontsize=10, fontweight="bold", color=NAVY)
    ax1.set_title("9B Binary Retention vs. Chain Length", fontsize=11, fontweight="bold", color=BLUE, pad=8)
    ax1.grid(True, linestyle="--", alpha=0.35)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.text(0.3, 51, "Median first divergence: token 18\n(Early 12-layer skip drift)", fontsize=8.8,
             fontweight="bold", color=AMBER, bbox=dict(boxstyle="round,pad=0.35", fc=AMBER_BG, ec=AMBER))

    # Right: cap=512 -> 1024 Continuation Verdict
    arms = ["Static24\n(24.0L)", "SkipLLM Online\n(24.01L)", "Dynamic-full\n(32.0L)"]
    acc_512 = [17.48, 25.78, 42.20]
    acc_1024 = [18.26, 26.31, 45.33]
    prec = ["7.2% finish\n(+34)", "5.4% finish\n(+23)", "23.9% finish!\n(+136, 4.4×)"]

    xa = np.arange(len(arms))
    w = 0.30
    ax2.bar(xa - w / 2, acc_512, w, label="Matched cap=512", color="#CBD5E1", edgecolor=NAVY, lw=0.8)
    ax2.bar(xa + w / 2, acc_1024, w, label="Extended cap=1,024", color=[AMBER, TEAL, BLUE], edgecolor=NAVY, lw=0.9)
    for idx in range(len(arms)):
        ax2.text(xa[idx] + w / 2, acc_1024[idx] + 1.2, f"{acc_1024[idx]:.1f}%\n{prec[idx]}",
                 ha="center", va="bottom", fontsize=8.3, fontweight="bold",
                 color=TEAL if idx == 1 else (BLUE if idx == 2 else NAVY))

    left, right = w / 2, 1 + w / 2
    ax2.plot([left, left, right, right], [38, 39.2, 39.2, 38], color=TEAL, lw=1.4)
    ax2.text((left + right) / 2, 40, "+8.05 pp", fontsize=9.3,
             fontweight="bold", color=TEAL, ha="center", va="bottom")

    ax2.set_ylim(0, 56)
    ax2.set_xticks(xa)
    ax2.set_xticklabels(arms, fontsize=9.2, fontweight="bold", color=NAVY)
    ax2.set_ylabel("Competition Accuracy (%, N=4,337)", fontsize=9.8, fontweight="bold", color=NAVY)
    ax2.set_title("Controlled cap=512 → 1,024 Continuation", fontsize=11, fontweight="bold", color=BLUE, pad=8)
    ax2.grid(axis="y", linestyle="--", alpha=0.35)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.legend(loc="upper left", fontsize=8.5, frameon=True, facecolor="white")

    fig.tight_layout(w_pad=2.2)
    fig.savefig(OUT / "fig_cap1024_decay.png", dpi=300)
    plt.close(fig)


# ---------------------------------------------------------------------------
# 11. Slide 15: Elastic Single-Checkpoint Serving Diagram
# ---------------------------------------------------------------------------
def make_elastic_serving():
    fig, ax = plt.subplots(figsize=(7.2, 3.8), dpi=300)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    ax.text(0.50, 0.87, "One 9B checkpoint in GPU memory", fontsize=16, fontweight="bold",
            color=NAVY, ha="center", va="center")
    ax.text(0.50, 0.75, "17.3 GiB in BF16", fontsize=11, color=SLATE, ha="center", va="center")
    ax.text(0.50, 0.59, "Router threshold τ", fontsize=11.5, fontweight="bold",
            color=NAVY, ha="center", va="center")

    arrow(ax, 0.47, 0.53, 0.25, 0.36, color=TEAL, lw=1.7)
    arrow(ax, 0.53, 0.53, 0.75, 0.36, color=BLUE, lw=1.7)
    ax.text(0.25, 0.27, "Online mode (τ = τ*)", fontsize=12.0, fontweight="bold",
            color=TEAL, ha="center", va="center")
    ax.text(0.25, 0.13, "1.304× end-to-end vs Native32\n85–93% retention on selected benchmarks",
            fontsize=9.4, color=NAVY, ha="center", va="center")
    ax.text(0.75, 0.27, "Full depth (τ → −∞)", fontsize=12.0, fontweight="bold",
            color=BLUE, ha="center", va="center")
    ax.text(0.75, 0.13, "Runs all 32 layers\nMatches Native32 on math and code",
            fontsize=9.4, color=NAVY, ha="center", va="center")

    fig.tight_layout(pad=0.1)
    fig.savefig(OUT / "fig_elastic_serving.png", dpi=300)
    plt.close(fig)


def make_9b_timing():
    timing = json.loads((EVIDENCE / "9b-timing-4090-batch1.json").read_text(encoding="utf-8"))
    arms = timing["arms"]
    labels = ["Online", "Static24", "Native32", "Dynamic-full"]
    keys = ["dynamic-online", "static24", "native32", "dynamic-full"]
    colors = [TEAL, AMBER, BLUE, "#94A3B8"]
    rows = np.arange(len(labels))
    metrics = [
        ("End-to-end (s/problem)", [arms[key]["mean_ms_per_problem"] / 1_000 for key in keys], 6.5, ".2f"),
        ("Decode (ms/token)", [arms[key]["decode_only_ms_per_token"] for key in keys], 45, ".1f"),
    ]
    fig, axes = plt.subplots(1, 2, sharey=True, figsize=(7.3, 3.9), dpi=300)
    fig.text(0.02, 0.96, "9B timing on RTX 4090", fontsize=13, fontweight="bold", color=NAVY, va="top")
    fig.text(0.02, 0.86, f"{timing['num_problems']} paired problems, batch {timing['batch_size']}, cap {timing['max_new_tokens']}",
             fontsize=9.5, color=SLATE, va="top")
    for ax, (heading, values, limit, precision) in zip(axes, metrics):
        ax.set_title(heading, loc="left", fontsize=11.0, color=NAVY, pad=12)
        ax.barh(rows, values, height=0.53, color=colors, zorder=3)
        ax.set_xlim(0, limit)
        ax.set_yticks(rows, labels, fontsize=9)
        ax.tick_params(axis="both", length=0, colors=SLATE, labelsize=10)
        ax.grid(axis="x", color=GRAY_BG, zorder=0)
        ax.spines[:].set_visible(False)
        for row, value in zip(rows, values):
            ax.text(value + limit * 0.024, row, format(value, precision), va="center", fontsize=10, color=NAVY)
    axes[0].invert_yaxis()
    fig.subplots_adjust(left=0.205, right=0.975, bottom=0.13, top=0.73, wspace=0.26)
    fig.savefig(OUT / "fig_9b_timing.png", dpi=300)
    plt.close(fig)


def make_negative_controls():
    pilot = json.loads((EVIDENCE / "v2-retrofit-pilot.json").read_text(encoding="utf-8"))["modes"]
    web = json.loads((EVIDENCE / "web250m-budget-audit.json").read_text(encoding="utf-8"))
    matched = web["score_budget_diagnostic"]["equal_26_layers"]
    gemma = json.loads((EVIDENCE / "gemma-e4b-branches.json").read_text(encoding="utf-8"))["single_request_12"]
    fig, (math, prose, decode) = plt.subplots(1, 3, figsize=(12.2, 4.3), dpi=300)
    baseline_colors = [BLUE, RED]

    for ax in (math, prose, decode):
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0, labelsize=9.5, colors=SLATE)

    math.set_title("Shared-KV retrofit", loc="left", fontsize=12.5, color=NAVY, fontweight="bold", pad=24)
    math_values = [pilot[name]["accuracy"] * 100 for name in ("native24", "dynamic-full")]
    math_bars = math.bar([0, 1], math_values, color=baseline_colors, width=0.52, zorder=3)
    math.bar_label(math_bars, fmt="%.1f%%", padding=5, fontsize=11, color=NAVY)
    math.set_xticks([0, 1], ["Native24", "Shared-KV"])
    math.set_ylim(0, 46)
    math.set_yticks([0, 10, 20, 30, 40])
    math.set_ylabel("Math accuracy (%)", color=SLATE)
    math.grid(axis="y", color=GRAY_BG, zorder=0)

    prose.set_title("FineWeb at 26 layers", loc="left", fontsize=12.5, color=NAVY, fontweight="bold", pad=24)
    delta = matched["delta_vs_static26"]
    lo, hi = matched["paired_ci95_vs_static26"]
    prose.axvline(0, color="#94A3B8", lw=1.3, ls="--")
    prose.errorbar(delta, 0, xerr=[[delta - lo], [hi - delta]], color=RED, fmt="o", lw=2, capsize=5, ms=6)
    prose.text(delta, 0.15, f"{delta:+.4f} BPB", ha="center", va="bottom", fontsize=11, color=NAVY)
    prose.set_xlim(-0.001, 0.0075)
    prose.set_ylim(-0.55, 0.55)
    prose.set_yticks([])
    prose.set_xticks([0, 0.002, 0.004, 0.006], ["0", "+0.002", "+0.004", "+0.006"])
    prose.set_xlabel("Dynamic minus Static26 (95% paired CI)", color=SLATE, fontsize=9.5)

    decode.set_title("Gemma cross-cycle skip", loc="left", fontsize=12.5, color=NAVY, fontweight="bold", pad=24)
    seconds = [gemma[name]["seconds"] for name in ("native", "raw-spread8-ffn")]
    bars = decode.bar([0, 1], seconds, color=baseline_colors, width=0.52, zorder=3)
    decode.bar_label(bars, fmt="%.1f s", padding=5, fontsize=11, color=NAVY)
    decode.set_xticks([0, 1], ["Native", "Skip 8 attention layers"])
    decode.set_ylim(0, 375)
    decode.set_yticks([0, 100, 200, 300])
    decode.set_ylabel("Total time for 12 problems (s)", color=SLATE)
    decode.grid(axis="y", color=GRAY_BG, zorder=0)

    fig.subplots_adjust(left=0.064, right=0.985, bottom=0.15, top=0.82, wspace=0.39)
    fig.savefig(OUT / "fig_negative_controls.png", dpi=300)
    plt.close(fig)


if __name__ == "__main__":
    make_motivation()
    make_arch_multigear()
    make_gather_scatter()
    make_data_four_arm()
    make_v3_bars()
    make_9b_timing()
    make_5arm_routing()
    make_multigear_mix()
    make_9b_multidomain()
    make_systems_offload()
    make_cap1024_decay()
    make_negative_controls()
    make_elastic_serving()
    print("Generated 13 visual assets in", OUT)
