"""Interleaved batch-one generation at controlled depth rates on the real ReaderLM shape."""

import argparse
import json
import random
import statistics
import time
from pathlib import Path

import torch
from torch.nn.attention import SDPBackend, sdpa_kernel

from native_reader_model import ReaderLM
from native_reader_web_train import make_router, shape_for, write_json


class MeasuredRouter:
    def __init__(self, model, threshold, forced, count, seed):
        self.model = model
        self.threshold = threshold
        self.flags = None
        if forced is not None:
            deep = round(forced * count)
            self.flags = [True] * deep + [False] * (count - deep)
            random.Random(seed).shuffle(self.flags)
        self.index = 0
        self.deep_tokens = 0
        self.skip = model.s.short_skip()

    def __call__(self, hidden):
        score = self.model.router(hidden).squeeze().float()
        threshold = self.threshold
        if self.flags is not None:
            threshold = -float("inf") if self.flags[self.index] else float("inf")
        deep = bool((score >= threshold).item())
        self.index += 1
        self.deep_tokens += int(deep)
        return () if deep else self.skip


def load_model(depth, vocab, length, checkpoint=None):
    model = ReaderLM(shape_for(depth, vocab, length), shared=True)
    if depth == 36:
        model.router = make_router(model.s.width)
    if checkpoint is None:
        model.init_weights()
    else:
        payload = torch.load(checkpoint, map_location="cpu", mmap=True, weights_only=True)["model"]
        model.load_state_dict(payload)
    return model.to(device="cuda", dtype=torch.bfloat16).eval()


@torch.inference_mode()
def generation(model, prompt, count, router):
    length = prompt.shape[1]
    cache = model.allocate(1, length + count)
    options = {"cache": cache, "last": True, "last_reader_only": True, "router": router, "router_residual": True}
    torch.cuda.synchronize()
    start = time.perf_counter()
    next_id = model(prompt, **options).argmax(-1)
    torch.cuda.synchronize()
    prefilled = time.perf_counter()
    for pos in range(length, length + count - 1):
        next_id = model(next_id, pos=pos, **options).argmax(-1)
    torch.cuda.synchronize()
    end = time.perf_counter()
    return {"ms": (end - start) * 1000, "prefill_ms": (prefilled - start) * 1000,
            "decode_ms": (end - prefilled) * 1000, "deep_tokens": router.deep_tokens if router else None}


def crossing(pairs, target):
    for (first_rate, first_ms), (second_rate, second_ms) in zip(pairs, pairs[1:]):
        if first_ms <= target <= second_ms and second_ms > first_ms:
            return first_rate + (second_rate - first_rate) * (target - first_ms) / (second_ms - first_ms)
    return None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--vocab", type=int, default=50257)
    parser.add_argument("--prompts", type=int, default=12)
    parser.add_argument("--prompt-tokens", type=int, default=512)
    parser.add_argument("--new-tokens", type=int, default=64)
    parser.add_argument("--deep-rates", type=float, nargs="+", default=[0.20, 0.25, 0.30, 0.35, 0.40])
    parser.add_argument("--dynamic", type=Path)
    parser.add_argument("--static", type=Path)
    parser.add_argument("--threshold", type=float)
    args = parser.parse_args()
    if args.dynamic is not None and (args.static is None or args.threshold is None):
        parser.error("Trained-model timing needs both weights and the calibrated threshold")
    torch.manual_seed(379)
    context = args.prompt_tokens + args.new_tokens
    dynamic = load_model(36, args.vocab, context, args.dynamic)
    static26 = load_model(26, args.vocab, context, args.static)
    cases = [("fixed26", static26, None)]
    if args.dynamic is None:
        cases.append(("fixed25", load_model(25, args.vocab, context), None))
        cases.extend((f"dynamic-{rate:g}", dynamic, rate) for rate in sorted(args.deep_rates))
    else:
        cases.extend((("dynamic", dynamic, None), ("fixed36", dynamic, 1.0)))
    prompts = torch.randint(args.vocab, (args.prompts + 1, args.prompt_tokens), device="cuda")
    rows = {key: [] for key, _, _ in cases}
    with sdpa_kernel(SDPBackend.FLASH_ATTENTION):
        for index, prompt in enumerate(prompts):
            offset = index % len(cases)
            for key, model, rate in cases[offset:] + cases[:offset]:
                router = None
                if key.startswith("dynamic"):
                    router = MeasuredRouter(model, args.threshold, rate, args.new_tokens, index)
                row = generation(model, prompt[None], args.new_tokens, router)
                if index:
                    rows[key].append(row)
            print(f"Completed interleaved prompt {index}/{args.prompts}", flush=True)
    means = {key: {"mean_ms": statistics.mean(r["ms"] for r in values),
                   "median_ms": statistics.median(r["ms"] for r in values)} for key, values in rows.items()}
    rates = [(sum(r["deep_tokens"] for r in rows[key]) / (len(rows[key]) * args.new_tokens), means[key]["mean_ms"])
             for key in rows if key.startswith("dynamic")]
    report = {"means": means, "measured_depth_rates_and_ms": rates, "rows": rows,
              "fixed26_equal_latency_deep_rate": crossing(rates, means["fixed26"]["mean_ms"]),
              "device": torch.cuda.get_device_name(), "torch": torch.__version__,
              "parameters": {"dynamic36": sum(p.numel() for p in dynamic.parameters()),
                             "static26": sum(p.numel() for p in static26.parameters())},
              "prompt_tokens": args.prompt_tokens, "new_tokens": args.new_tokens,
              "route": "fixed depth schedule with live MLP and host decision" if args.dynamic is None else "online"}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    write_json(args.out, report)
    print(json.dumps({key: value for key, value in report.items() if key != "rows"}, indent=2))


if __name__ == "__main__":
    main()
