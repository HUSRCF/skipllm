"""Generate sealed code prompts with one BF16 Qwen3.5 model per MI250 GCD."""

import argparse
import json
import os
import subprocess
import time
from pathlib import Path

from native_reader_gpu_availability import amd_smi, reserve_idle_rocm
from qwen_math_cot_rollout import STOP_TOKEN_IDS
from teacher_rollouts import digest, read_jsonl, write_jsonl


def save_json(path, value):
    pending = path.with_suffix(".part")
    pending.write_text(json.dumps(value, indent=2) + "\n")
    pending.replace(path)


def sample(model, tokenizer, batch, args, seed):
    import torch

    inputs = tokenizer.apply_chat_template(
        [prompt["messages"] for prompt in batch], tokenize=True, return_dict=True,
        add_generation_prompt=True, enable_thinking=False, padding=True, return_tensors="pt",
    )
    width = inputs["input_ids"].shape[1]
    if width + args.cap > 2048:
        raise ValueError("Code generation exceeds declared context")
    if "<think>\n\n</think>\n\n" not in tokenizer.decode(inputs["input_ids"][0, -12:]):
        raise ValueError("Missing non-thinking generation prefix")
    options = {"do_sample": False} if args.mode == "greedy" else {
        "do_sample": True, "temperature": 0.7, "top_p": 0.95, "top_k": 0,
    }
    try:
        with torch.inference_mode():
            torch.manual_seed(seed)
            output = model.generate(**inputs.to("cuda"), eos_token_id=list(STOP_TOKEN_IDS),
                                    pad_token_id=tokenizer.pad_token_id, max_new_tokens=args.cap, **options)
        return output[:, width:].tolist()
    except RuntimeError as error:
        if "out of memory" not in str(error).lower() or len(batch) < 2:
            raise
    del inputs
    torch.cuda.empty_cache()
    mid = len(batch) // 2
    return sample(model, tokenizer, batch[:mid], args, seed) + sample(model, tokenizer, batch[mid:], args, seed + mid)


def run(args, rows, plan):
    import torch
    from transformers import AutoTokenizer, Qwen3_5ForConditionalGeneration

    from native_reader_qwen35_pilot import configure_delta_kernel

    torch.set_num_threads(1)
    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    tokenizer.padding_side = "left"
    model = Qwen3_5ForConditionalGeneration.from_pretrained(
        args.model, local_files_only=True, dtype=torch.bfloat16, attn_implementation="sdpa",
    ).eval().to("cuda")
    kernel = configure_delta_kernel(model.model.language_model, "native")
    if "fla" not in str(kernel).casefold():
        raise RuntimeError(f"Expected the ROCm FLA Gated DeltaNet kernel. Got {kernel!r}")
    print(json.dumps({"device": args.device, "questions": len(rows), "gdn_kernel": kernel}), flush=True)
    results = []
    for start in range(0, len(rows), args.batch_questions):
        batch = rows[start:start + args.batch_questions]
        path = args.out / f"batch-{start:06d}.jsonl"
        receipt = path.with_suffix(".meta.json")
        if receipt.is_file():
            record = json.loads(receipt.read_text())
            if digest(path) != record["raw_sha256"]:
                raise ValueError("Saved ROCm batch has changed")
            records = read_jsonl(path)
        else:
            begin = time.monotonic()
            outputs = sample(model, tokenizer, batch, args, 379 + start)
            records = []
            for prompt, ids in zip(batch, outputs, strict=True):
                stop = next((i for i, token in enumerate(ids) if token in STOP_TOKEN_IDS), None)
                records.append({"id": prompt["id"], "sample": 0,
                                "text": tokenizer.decode(ids if stop is None else ids[:stop]),
                                "completion_tokens": len(ids) if stop is None else stop + 1,
                                "finish_reason": "length" if stop is None else "stop"})
            write_jsonl(path, records)
            record = {"questions": len(batch), "samples": len(records), "raw_sha256": digest(path),
                      "generation_seconds": time.monotonic() - begin,
                      "generated_tokens": sum(row["completion_tokens"] for row in records)}
            save_json(receipt, record)
        if [(r["id"], r["sample"]) for r in records] != [(p["id"], 0) for p in batch]:
            raise ValueError("Saved ROCm batch slots differ from the assignment")
        results.extend(records)
        print(json.dumps({"saved": len(results), "total": len(rows), **record}), flush=True)
    raw = args.out / "raw.jsonl"
    write_jsonl(raw, results)
    save_json(args.out / "shard-meta.json", {"questions": len(rows), "traces": len(results), "device": args.device,
                                            "plan_sha256": digest(plan), "raw_sha256": digest(raw), "gdn_kernel": kernel})


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--device", type=int, required=True)
    for name in ("data", "model", "out"):
        p.add_argument(f"--{name}", type=Path, required=True)
    p.add_argument("--mode", choices=("greedy", "sample1"), required=True)
    p.add_argument("--cap", type=int, default=1024)
    p.add_argument("--batch-questions", type=int, default=64)
    args = p.parse_args()
    plan_path = args.data / "plan.json"
    plan = json.loads(plan_path.read_text())
    train = args.data / "train-prompts.jsonl"
    if digest(train) != plan["sha256"][train.name] or digest(args.model / "config.json") != plan["model_config_sha256"]:
        raise ValueError("ROCm generation inputs differ from their sealed manifest")
    rows = read_jsonl(train)
    if not rows or len(rows) != plan["questions"] or any(r["partition"] != "train" for r in rows):
        raise ValueError("Expected a sealed nonempty training shard")
    buses = json.loads(subprocess.check_output(["rocm-smi", "--showbus", "--json"], text=True))
    bdf = buses[f"card{args.device}"]["PCI Bus"].lower()
    target = next(card for card in amd_smi("list") if card["bdf"].lower() == bdf)
    reservation = reserve_idle_rocm(target["gpu"], target["uuid"])
    if reservation is None:
        raise RuntimeError(f"HIP {args.device} is busy")
    with reservation[1]:
        os.environ["ROCR_VISIBLE_DEVICES"] = str(args.device)
        os.environ.pop("HIP_VISIBLE_DEVICES", None)
        os.environ.pop("CUDA_VISIBLE_DEVICES", None)
        args.out.mkdir(parents=True, exist_ok=True)
        run(args, rows, plan_path)


if __name__ == "__main__":
    main()
