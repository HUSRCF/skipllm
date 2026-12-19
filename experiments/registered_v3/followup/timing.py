"""Validate a same-device, paired, segmented decode timing design without launching CUDA."""
import argparse
import random
import sys

from common import OLD, ROOT, checked, dynamic, emit, fingerprint, hardtrunc, require, sha, source

sys.path.insert(0, str(ROOT))
from transformers import AutoTokenizer
from qwen_math_cot_eval import select_stratified_timing_prompts

TRIALS_SHA = "8efd86d85b1b599a4fddfd33f929ff66fe42fbed5b89e2e53afa753bd297f3c1"


def rotation():
    # Matched prompts, six blocks, balanced positions. No load or capture time in trials.
    names = ["hard-eager", "hard-graph", "online-eager", "online-graph"]
    rng = random.Random(719)
    result = []
    for _ in range(3):
        rng.shuffle(names)
        result.extend([names.copy(), names[::-1]])
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scale", choices=["08b", "4b"], required=True)
    parser.add_argument("--require-ready", action="store_true")
    args = parser.parse_args()
    plan, prompts, digest = source("pilot")
    trials = checked(OLD / "eval-pilot/timing-4090-batch1.json", TRIALS_SHA)
    panel = select_stratified_timing_prompts(list(prompts.values()), 48, seed=719)
    ids = [p["id"] for p in panel]
    require(len(set(ids)) == 48 and trials["max_new_tokens"] == 384 and trials["batch_size"] == 1,
            "Timing recipe mismatch")
    for name, trial in trials["per_problem_trials"].items():
        require(ids == [r["id"] for r in trial], f"Panel order changed for {name}")
    base, dyn = dynamic(plan, args.scale)
    tokenizer = AutoTokenizer.from_pretrained(base, local_files_only=True)
    lengths = [len(tokenizer.apply_chat_template(p["messages"], tokenize=True, add_generation_prompt=True,
                                                  enable_thinking=False, return_dict=False)) for p in panel]
    if args.scale == "08b":
        require(lengths == [r["prompt_tokens"] for r in trials["per_problem_trials"]["dynamic-online"]],
                "Chat template changed")
        require(trials["threshold"] == dyn["locked_tau"], "Wrong locked threshold")
    hard = hardtrunc(args.scale)
    order = rotation()
    blocks = [dict(first=i * 8, n=8, ids_sha256=fingerprint(ids[i*8:i*8+8]), order=o)
              for i, o in enumerate(order)]
    emit(f"timing-{args.scale}", dict(
        status="inputs_verified" if hard else "pending_hardtrunc24", panel="registered-v2/pilot",
        scale=args.scale, pilot_prompts_sha256=digest, panel_seed=719, panel_order_sha256=fingerprint(ids),
        n=48, prompt_tokens=sum(lengths), dynamic=dyn, hardtrunc=hard,
        inference=dict(device="one exclusive RTX 4090", backend="sdpa", dtype="bf16", batch=1,
                       max_new_tokens=384, enable_thinking=False, greedy=True, blocks=blocks,
                       exclude=["checkpoint_load", "tokenization", "capture", "warmup"],
                       require_equal_eager_graph=["generated_token_ids", "depths", "stop_reason"],
                       metrics=["prefill_through_first_token_ms", "decode_ms", "decode_steps",
                                "decode_ms_per_step", "end_to_end_ms", "p50_ms", "p90_ms",
                                "decode_layer_steps", "truncations", "peak_reserved_bytes"]),
        decoder_sha256=sha(ROOT / "experiments/segmented_decode/segmented.py")))
    if args.require_ready and hard is None:
        raise SystemExit("Blocked. HardTrunc24 training receipt is pending.")


if __name__ == "__main__":
    main()
