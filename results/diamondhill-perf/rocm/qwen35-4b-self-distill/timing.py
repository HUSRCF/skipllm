"""Interleaved 4090 decode replay with the original 4B text weights."""

import argparse
import json
from pathlib import Path
import time

import numpy as np
import torch

from native_reader_gpu_availability import check_timing_gpu
from native_reader_qwen35_pilot import configure_delta_kernel, write_json
from native_reader_qwen35_pilot_speed import load_text_teacher
from qwen_native_skip import NativeSkipLM


@torch.inference_mode()
def measure(model, row, routes, prompt_tokens):
    cache = model.make_cache()
    torch.cuda.synchronize()
    start = time.perf_counter()
    model.prefill_and_first_token(row[:, :prompt_tokens], cache)
    torch.cuda.synchronize()
    split = time.perf_counter()
    for index, deep in enumerate(routes, start=prompt_tokens):
        model.decode_step(row[:, index:index + 1], cache, index, threshold=0.0, force_deep=deep)
    torch.cuda.synchronize()
    end = time.perf_counter()
    return {"prefill_ms": (split - start) * 1000, "decode_ms": (end - split) * 1000,
            "total_ms": (end - start) * 1000}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("model", "rows", "out"):
        parser.add_argument(f"--{name}", required=True, type=Path)
    parser.add_argument("--prompts", type=int, default=8)
    parser.add_argument("--prompt-tokens", type=int, default=512)
    parser.add_argument("--decode-tokens", type=int, default=64)
    args = parser.parse_args()

    torch.set_num_threads(1)
    torch.manual_seed(41)
    check_timing_gpu()
    teacher = load_text_teacher(args.model)
    kernel = configure_delta_kernel(teacher, "native")
    if not kernel.startswith("fla."):
        raise RuntimeError(f"Expected native FLA, found {kernel}")
    teacher.cuda()
    dynamic = NativeSkipLM(teacher, "dyn20_32").cuda().bfloat16().eval()
    static = NativeSkipLM(teacher, "static24_l1_16_l25_32").eval()
    full = NativeSkipLM(teacher, "native24").eval()
    rows = np.memmap(args.rows, mode="r", dtype="<u4").reshape(-1, 1025)
    if args.prompts > len(rows) or args.prompt_tokens + args.decode_tokens > rows.shape[1]:
        parser.error("Requested replay lengths exceed the available rows")
    panel = torch.from_numpy(rows[:args.prompts].astype(np.int64)).cuda()
    arms = {"static24": (static, 1.), "full32": (full, 1.)}
    arms.update({f"dynamic{rate}": (dynamic, rate / 100) for rate in (20, 25, 30, 35)})
    rng = np.random.default_rng(41)
    for model, rate in arms.values():
        measure(model, panel[:1], [True] * 8, args.prompt_tokens)
    records = {name: [] for name in arms}
    for row in panel:
        check_timing_gpu()
        order = rng.permutation(args.decode_tokens)
        for name in rng.permutation(list(arms)):
            model, rate = arms[name]
            routes = (order < round(rate * args.decode_tokens)).tolist()
            entry = measure(model, row[None], routes, args.prompt_tokens)
            records[name].append({"deep_steps": sum(routes), **entry})
    check_timing_gpu()
    summary = {name: {key: float(np.median([row[key] for row in report]))
                      for key in ("prefill_ms", "decode_ms", "total_ms")}
               for name, report in records.items()}
    output = dict(device=torch.cuda.get_device_name(), torch=str(torch.__version__), kernel=kernel,
                  prompt_tokens=args.prompt_tokens, decode_tokens=args.decode_tokens,
                  summary=summary, records=records)
    write_json(args.out, output)
    print(json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
