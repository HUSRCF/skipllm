"""Rebuild the vector and PNG report figures from archived aggregate results."""

from datetime import datetime, timezone
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


ROOT = Path(__file__).resolve().parent
EVIDENCE = ROOT / "evidence"
FIGURES = ROOT / "figures"
INK = "#152536"
BLUE = "#235789"
TEAL = "#007f80"
AMBER = "#a96916"
GRAY = "#687688"


def load(name):
    return json.loads((EVIDENCE / f"{name}.json").read_text())


def save(fig, name):
    FIGURES.mkdir(exist_ok=True)
    fig.savefig(FIGURES / f"{name}.pdf", bbox_inches="tight", pad_inches=0.16,
                metadata={"CreationDate": datetime(2026, 12, 9, tzinfo=timezone.utc),
                          "Title": name.replace("-", " ").title()})
    fig.savefig(FIGURES / f"{name}.png", bbox_inches="tight", pad_inches=0.16, dpi=180)
    plt.close(fig)


def accuracy_intervals():
    v3 = load("v3-test-unified")["scales"]
    v4 = load("v4-competition")["guardrail_2_competition_dual_track"]["pooled_unseen_competition_joint_mcnemar"]
    pool = v4["all_unseen_competition_4337_minerva_olympiad_amc"]
    nine = load("9b-math-three-arm-paired")
    rows = [
        ("0.8B v3\nRegistered test · N=6,101", v3["08b"]["paired_comparisons"]["dynamic-online_vs_static18"]["all"]["new"], BLUE),
        ("4B v3\nRegistered test · N=6,101", v3["4b"]["paired_comparisons"]["dynamic-online_vs_static24"]["all"]["new"], BLUE),
        ("4B v4\nDisjoint competitions · N=4,337", pool["paired_significance"]["online_minus_static24"], TEAL),
        ("9B Stage 2\nDisjoint competitions · N=4,337", nine["online_minus_static24"], AMBER),
    ]
    fig, ax = plt.subplots(figsize=(7.1, 3.25), layout="constrained")
    for y, (_, outcome, color) in enumerate(rows):
        diff = 100 * outcome["diff_b_minus_a"]
        low, high = [100 * x for x in outcome["paired_ci95"]]
        ax.errorbar(diff, y, xerr=[[diff - low], [high - diff]], fmt="o",
                    color=color, markersize=7, capsize=4, linewidth=2)
        ax.text(high + 0.28, y, f"{diff:+.2f} pp", ha="left", va="center", color=color)
    ax.axvline(0, lw=1, color=GRAY, linestyle="--")
    ax.set(yticks=range(len(rows)), yticklabels=[label for label, _, _ in rows],
           xlim=(-0.5, 14.5), ylim=(len(rows) - 0.35, -0.65),
           xlabel="Online minus static accuracy (percentage points)")
    ax.set_title("Paired accuracy at the locked operating points", loc="left", color=INK, pad=13)
    ax.grid(axis="x", color="#dbe3e9", linewidth=0.7)
    ax.set_axisbelow(True)
    save(fig, "paired-accuracy")


def competition_latency():
    arms = load("v4-math500-timing")["all_162_nonoverlap"]["arms"]
    fig, ax = plt.subplots(figsize=(6.9, 3.45), layout="constrained")
    styles = {
        "dynamic-online": ("Online", TEAL, 8, 3),
        "static24": ("Static24", GRAY, 8, -12),
        "dynamic-full": ("Dynamic-full", BLUE, -13, 14),
        "native32": ("Native32", AMBER, -30, -16),
    }
    for key, (name, color, dx, dy) in styles.items():
        row = arms[key]
        x = row["mean_ms_per_problem"] / 1000
        y = 100 * row["accuracy"]
        ax.scatter(x, y, s=70, color=color, zorder=3)
        ax.annotate(f"{name} · {row['correct']}/{row['problems']}", (x, y),
                    xytext=(dx, dy), textcoords="offset points", color=color,
                    ha="left" if dx > 0 else "right", va="center")
    ax.set(xlim=(8.55, 12.25), ylim=(13, 40), xlabel="Mean time per problem (s)",
           ylabel="Exact-answer accuracy (%)")
    ax.set_title("4B v4 on the same 162 competition problems", loc="left", color=INK, pad=13)
    ax.grid(color="#dbe3e9", linewidth=0.7)
    ax.set_axisbelow(True)
    save(fig, "competition-latency")


def multigear_depth():
    data = load("multigear-internal-accuracy")
    paired = data["pooled_paired_four_main"]
    fig, ax = plt.subplots(figsize=(6.9, 3.55), layout="constrained")
    depths = (20, 24, 28, 32)
    fixed_acc = [100 * paired[f"forced-{d}"]["arm_a_acc"] for d in depths]
    ax.plot(depths, fixed_acc, "-o", color=GRAY, label="Fixed depth, same checkpoint")
    for arm, label, color, hollow, dx, dy in (
        ("four-main", "Four depths (same ckpt)", TEAL, False, 9, 10),
        ("same-weight-binary", "Binary (same ckpt)", BLUE, False, -9, -8),
        ("v4-terminal-binary", "Indep. v4 binary", AMBER, True, -9, 3),
    ):
        counts = {}
        for p in data["panels"].values():
            for depth, count in p["arms"][arm]["decode_depth_counts"].items():
                counts[int(depth)] = counts.get(int(depth), 0) + count
        x = sum(depth * count for depth, count in counts.items()) / sum(counts.values())
        acc = paired["same-weight-binary"]["arm_b_acc"] if arm == "four-main" else paired[arm]["arm_a_acc"]
        if hollow:
            ax.scatter(x, 100 * acc, facecolors="white", edgecolors=color, linewidths=2.0, s=74, zorder=4)
        else:
            ax.scatter(x, 100 * acc, color=color, s=80, zorder=5)
        ax.annotate(f"{label} · {100 * acc:.2f}%", (x, 100 * acc),
                    xytext=(dx, dy), textcoords="offset points", color=color,
                    ha="left" if dx > 0 else "right", va="center")
    ax.set(xlabel="Mean executed layers per decode token", ylabel="Exact-answer accuracy (%)",
           xticks=depths, xlim=(18.6, 32.6), ylim=(32, 87))
    ax.set_title("Depth selection on the internal 534-question panel", loc="left", color=INK, pad=13)
    ax.grid(color="#dbe3e9", linewidth=0.7)
    ax.set_axisbelow(True)
    ax.legend(loc="lower right", frameon=False)
    save(fig, "multigear-depth")


if __name__ == "__main__":
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 10, "pdf.fonttype": 42,
        "axes.spines.top": False, "axes.spines.right": False, "text.color": INK,
        "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK,
    })
    accuracy_intervals()
    competition_latency()
    multigear_depth()
