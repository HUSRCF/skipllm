"""Publish the supplementary five-point curve and cross-scale paired math table."""

import subprocess
import time

import supplement as evaluation

from qwen_math_cot_eval import paired_accuracy_comparison
from teacher_rollouts import read_jsonl


ROOT = evaluation.OUT
BASE4 = evaluation.RESULTS/"qwen35-4b-v4-scalemax-20261205"
BASE9 = evaluation.RESULTS/"qwen35-9b-stage2-eval-20261209"


def wait_for(path, name):
    while not path.is_file():
        running = subprocess.run(["tmux", "has-session", "-t", f"={name}"],
                                 stderr=subprocess.DEVNULL).returncode == 0
        if not running and not path.is_file():
            raise RuntimeError(f"{name} exited while waiting for {path}")
        time.sleep(30)


def scores(path):
    rows = read_jsonl(path)
    return {row["id"]: row["status"]=="correct" for row in rows}


def prior9(root, arm):
    d = root/"arms"/arm/"decode/math-primary"
    return scores(d/arm/"audit.jsonl"), evaluation.read(d/"summary.json")["decode_depth"]["mean_decoding_layers"]


def main():
    for scale in ("4b","9b"):
        wait_for(ROOT/f"eval-{scale}/complete.json", f"skipllm-v2-public-{scale}")
    wait_for(ROOT/"timing/timings.json", "skipllm-v2-timing")
    timing = evaluation.read(ROOT/"timing/timings.json")
    roster = [row["id"] for row in read_jsonl(evaluation.REG/"test-prompts.jsonl")]
    four9, depth_four9 = prior9(evaluation.TRAIN9/"evaluation", "four-gear-online")
    full9, depth_full9 = prior9(evaluation.TRAIN9/"evaluation", "four-gear-full")
    binary9, depth_binary9 = prior9(BASE9, "dynamic-online")
    four4 = scores(ROOT/"eval-4b/locked/audit.jsonl")
    depth_four4 = evaluation.read(ROOT/"eval-4b/locked/summary.json")["slices"]["all"]["mean_decode_layers"]
    mapping = evaluation.read(BASE4/"panels-v4-final/hendrycks-map.json")["minerva_math"]
    binary4 = {}
    tokens_4b, layers_4b = 0, 0
    current = "dynamic-online"
    for name in ("minerva_math","amc2023","olympiadbench"):
        path = BASE4/f"evaluation-dual-track/nonoverlap/{name}"
        for ident, correct in scores(path/current/"audit.jsonl").items():
            binary4[mapping[ident] if name=="minerva_math" else ident] = correct
        for raw in read_jsonl(path/current/"merged-raw.jsonl"):
            steps = len(raw["decode_routes"])
            short, full = raw["short_depth"], raw["full_depth"]
            tokens_4b += steps
            layers_4b += short * steps + (full - short) * sum(raw["decode_routes"])
    def row(correct, depth=None):
        if correct.keys() != set(roster):
            raise ValueError("Comparison has a different public math problem roster")
        return {"questions":len(roster), "correct":sum(correct.values()), "accuracy":sum(correct.values())/len(roster),
                "public_mean_layers":depth}
    matrix = {"4b_binary":row(binary4,layers_4b/tokens_4b), "4b_four_gear":row(four4,depth_four4),
              "9b_binary":row(binary9,depth_binary9), "9b_four_gear":row(four9,depth_four9)}
    comparisons = {
        "4b_four_minus_binary": paired_accuracy_comparison(four4,binary4,roster,full_precision=True),
        "9b_four_minus_binary": paired_accuracy_comparison(four9,binary9,roster,full_precision=True),
    }
    frontier = {}
    for name in ("22.5","locked","25.2","27.0","32.0"):
        if name == "locked":
            value = row(four9, depth_four9)
        elif name == "32.0":
            value = row(full9, depth_full9)
        else:
            d = ROOT/"eval-9b"/name
            v = evaluation.read(d/"summary.json")["slices"]["all"]
            value = row(scores(d/"audit.jsonl"), v["mean_decode_layers"])
        frontier[name] = dict(value, timing={k:timing["arms"][name][k] for k in (
            "mean_ms_per_problem","p50_ms_per_problem","p90_ms_per_problem","mean_decode_layers",
            "decode_ms_per_token","verdicts")})
    result = {"public_math_questions":len(roster), "generation_cap":512, "cross_scale":matrix,
              "paired_comparisons":comparisons, "9b_frontier":frontier,
              "timing_both_correct":timing["both_correct_vs_full"],
              "existing_9b_full_backend":"DiamondHill MI250",
              "supplement_backend":"RTX 4090"}
    path=ROOT/"supplement-summary.json"
    evaluation.seal(path,result)
    print(path,flush=True)


if __name__=="__main__":
    main()
