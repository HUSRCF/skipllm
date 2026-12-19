"""Cross-check the published December 19 comparisons using only aggregate JSON."""
import json
from math import comb, isclose
from pathlib import Path

EVIDENCE = Path(__file__).resolve().parent / "evidence"


def load(name):
    return json.loads((EVIDENCE / f"{name}.json").read_bytes())


def require(condition, label):
    if not condition:
        raise ValueError(label)


def exact(wins, losses):
    n = wins + losses
    return min(1.0, 2 * sum(comb(n, k) for k in range(min(wins, losses) + 1)) / (1 << n))


def check_hardtrunc():
    data = load("v3-hardtrunc18-paired")
    arms = data["all"]["per_arm"]
    for key, pair in data["all"]["paired"].items():
        require(arms["hard"]["correct"] - arms[key]["correct"] == pair["wins"] - pair["losses"],
                f"HardTrunc18 vs {key}")
        require(isclose(exact(pair["wins"], pair["losses"]), pair["p"]), f"p-value vs {key}")
    for key, result in arms.items():
        for field in ("n", "correct", "truncated"):
            total = sum(data[s]["per_arm"][key][field] for s in ("gsm8k", "math", "mathqa"))
            require(result[field] == total, f"{key} {field}")
    depth = load("v3-hardtrunc18-observed-depth")["08b"]
    require(round(arms["dyn"]["mean_decode_depth"], 3) == depth, "Online depth")
    pilot = load("v3-hardtrunc18-pilot")["arms"]
    d32 = pilot["cot-warmup-online-d32"]
    require(isclose(d32["mean_depth"], 15 + 9 * 19233 / 57524), "Pilot d32 route count")
    require(d32["correct"] - pilot["hard"]["correct"] == d32["losses_h"] - d32["wins_h"],
            "Pilot HardTrunc18 pairing")
    require(load("v3-randomdepth-pilot")["checkpoint_sha256"] == load("v3-randomdepth-recovery")["best_sha256"],
            "RandomDepth recovery")
    rnd = load("v3-randomdepth-test")
    require(rnd["checkpoint_sha256"] == load("v3-randomdepth-pilot")["checkpoint_sha256"],
            "RandomDepth pilot / test weights")
    counts = rnd["layer_histogram"]
    steps = sum(counts.values())
    require(steps == rnd["decode_steps"] and set(counts) == {"15", "24"}, "RandomDepth routes")
    require(round(sum(int(k) * n for k, n in counts.items()) / steps, 4) == rnd["mean_decode_layers"],
            "RandomDepth mean depth")
    stat = rnd["paired_vs_v3"]["candidate_minus_dynamic-online"]
    a, b = stat["a_only_wins"], stat["b_only_wins"]
    require(stat["count"] == rnd["questions"] == arms["dyn"]["n"] and
            a - b == arms["dyn"]["correct"] - rnd["correct"] and
            isclose(stat["mcnemar_exact_p"], exact(a, b)), "RandomDepth vs Online")


def check_9b():
    a, c = load("9b-scimcq-schedule"), load("9b-bilingual-schedule")
    require(c["parent_schedule"] == a["schedule_sha256"], "C schedule provenance")
    for field in ("steps", "unique_questions", "sft_exposures", "stage2_replay_windows",
                  "sft_replay_positions", "seam_schedule_sha256"):
        require(a[field] == c[field], field)
    require(a["sft_exposures"] == 64*a["steps"] and a["sft_replay_positions"] == 4096*4*a["steps"],
            "SFT / replay totals")
    for step in ("1995", "3990", "bell"):
        for name, panels in load("9b-bilingual-" + step).items():
            if not name.startswith("vs_A_"):
                continue
            for panel, row in panels.items():
                for split, pair in row["slices"].items():
                    label = f"{step}/{name}/{panel}/{split}"
                    ref, new, stat = pair["reference"], pair["candidate"], pair["paired"]
                    wins, losses = stat["b_only_wins"], stat["a_only_wins"]
                    require(ref["n"] == new["n"] == stat["count"], label)
                    require(new["correct"] - ref["correct"] == wins - losses, label)
                    require(isclose(exact(wins, losses), stat["mcnemar_exact_p"]), label)
                    if step == "1995":
                        require(wins == losses == 0, label)
    ac = load("9b-bilingual-bell")["vs_A_bell"]
    bell = load("9b-scimcq-bell")["vs_standard"]
    for name, row in ac.items():
        for split, pair in row["slices"].items():
            require(pair["reference"] == bell[name]["slices"][split]["candidate"], f"Shared A {name}/{split}")
    for label, diag in load("9b-length-diagnostic").items():
        require(diag["C_correct"] - diag["A_correct"] ==
                diag["net_truncation_transitions"] + diag["both_finished_delta"], label)
    depth = ac["math-primary"]["slices"]["all"]["reference"]["mean_decode_layers"]
    require(isclose(depth, load("9b-scimcq-selection")["competition_depth"]), "Selected operating point")
    graph = load("9b-scimcq-graph")
    times = load("9b-scimcq-timing-ratios")
    require(graph["matched"] and times["measurement"] == graph["verified"], "Timing receipt")
    for name, trial in graph["panel"].items():
        eager, captured = trial["eager"], trial["graph"]
        require(eager["n"] == captured["n"] == 48 and eager["decode_steps"] == captured["decode_steps"], name)
        ratio = times["comparisons"]["eager_over_graph"][name]["e2e"]["ratio"]
        require(isclose(ratio, eager["mean_ms"] / captured["mean_ms"]), name)


if __name__ == "__main__":
    check_hardtrunc()
    check_9b()
    print("Verified paired differences, exact tests, schedule totals, selected depth and timings.")
