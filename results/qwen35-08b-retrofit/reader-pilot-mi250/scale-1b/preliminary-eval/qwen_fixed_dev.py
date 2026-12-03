"""Development-only quality checks for the completed one-billion-token fixed arm."""

import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import torch
from transformers import AutoTokenizer, Qwen3_5ForConditionalGeneration

from native_reader_qwen35_pilot import Batches, Student, configure_delta_kernel, loss_batch, write_json
from native_reader_qwen35_pilot_diagnostics import development_rows
from native_reader_qwen35_scale_eval import answer, answer_metrics, decode_answer, qa_examples, teacher_answer


def qa_panel(root, tokenizer, task, *, prompt_style="chat"):
    count = 256
    examples, sources = qa_examples(root, tokenizer, 512, prompt_style=prompt_style)
    reserved = {item[0] for item in examples[task][:count]}
    candidates = examples[task][count:]
    if task == "SQuAD":
        data = json.loads((root / sources[task]["file"]).read_text())["data"]
        context = {qa["id"]: para["context"] for article in data for para in article["paragraphs"] for qa in para["qas"]}
        passages = {context[identifier] for identifier in reserved}
        candidates = [row for row in candidates if context[row[0]] not in passages]
    return candidates, reserved, sources[task]


@torch.inference_mode()
def fineweb(out, model, teacher, data, manifest, design):
    dev = Batches(data, manifest["row_length"], manifest["splits"]["dev"])
    calibration, _ = development_rows(len(dev.rows))
    args = argparse.Namespace(topk=design["topk"], chunk=design["chunk"], kl_direction=design["kl_direction"])
    rows = []
    for subset in np.split(calibration, len(calibration) // 8):
        tokens = torch.as_tensor(dev.rows[subset].astype(np.int64), device="cuda")
        _, metrics, _, _ = loss_batch(model, model, teacher, tokens, args, 0., training=False, dual=False)
        rows.append({name: value.item() for name, value in metrics.items()})
    averaged = {name: float(np.mean([row[name] for row in rows])) for name in rows[0]}
    result = dict(split="FineWeb calibration rows", rows=len(calibration), tokens=len(calibration)*design["context"],
                  static_ppl=math.exp(averaged["deep_ce"]), teacher_ppl=math.exp(averaged["teacher_ce"]), **averaged)
    write_json(out / "fineweb-calibration.json", result)
    print(json.dumps(result), flush=True)


def load_fixed18(out):
    pair = out.parent
    data = pair.parent / "data-1b-t512"
    model_path = pair.parent.parent / "models/Qwen3.5-0.8B"
    torch.set_num_threads(1)
    torch.cuda.set_device(0)
    state = torch.load(pair / "static18/resume.pt", map_location="cpu", weights_only=True, mmap=True)
    design = state["design"]
    manifest_bytes = (data / "manifest.json").read_bytes()
    if state["step"] != 61440 or design["arm"] != "static18":
        raise ValueError("Expected the fixed 18-layer final checkpoint")
    if hashlib.sha256(manifest_bytes).hexdigest() != design["data_manifest_sha256"]:
        raise ValueError("The development data differ from the registered source")
    if hashlib.sha256((model_path / "config.json").read_bytes()).hexdigest() != design["config_sha256"]:
        raise ValueError("The teacher config differs from the registered model")
    teacher = Qwen3_5ForConditionalGeneration.from_pretrained(
        model_path, local_files_only=True, dtype=torch.bfloat16, attn_implementation="sdpa"
    ).model.language_model.eval().requires_grad_(False)
    kernel = configure_delta_kernel(teacher, "native")
    if kernel != design["gdn_kernel"]:
        raise RuntimeError(f"Unexpected linear-attention kernel {kernel}")
    model = Student(teacher, "static18")
    model.load_state_dict(state["model"])
    model = model.eval().requires_grad_(False).to(device="cuda", dtype=torch.float32)
    teacher.cuda()
    tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
    return model, teacher, tokenizer, data, json.loads(manifest_bytes), design, state["step"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", choices=("PopQA", "SQuAD"), required=True)
    parser.add_argument("--count", type=int, default=64)
    parser.add_argument("--fineweb", action="store_true")
    parser.add_argument("--prompt-style", choices=("chat", "plain-four-shot"), default="chat")
    args = parser.parse_args()
    out = Path(__file__).resolve().parent
    model, teacher, tokenizer, data, manifest, design, step = load_fixed18(out)
    if args.fineweb:
        fineweb(out, model, teacher, data, manifest, design)
    candidates, reserved, source = qa_panel(out / "qa", tokenizer, args.task, prompt_style=args.prompt_style)
    subset = candidates[:args.count]
    if len(subset) != args.count or any(row[0] in reserved for row in subset):
        raise ValueError("The preliminary panel overlaps the reserved question IDs or is incomplete")
    eos = {tokenizer.eos_token_id, tokenizer.convert_tokens_to_ids("<|im_end|>"),
           tokenizer.convert_tokens_to_ids("<|endoftext|>")}
    first_line = args.prompt_style == "plain-four-shot"
    stop = tokenizer if first_line else None
    records = []
    for index, (identifier, prompt, gold) in enumerate(subset, start=1):
        emitted, *_ = answer(model, prompt, None, eos, 24, newline_tokenizer=stop)
        outputs = {"static18": emitted, "teacher": teacher_answer(teacher, prompt, eos, 24, newline_tokenizer=stop)}
        row = dict(id=identifier)
        for arm, tokens in outputs.items():
            prediction = decode_answer(tokenizer, tokens, first_line=first_line)
            em, f1 = answer_metrics(prediction, gold)
            row[arm] = dict(prediction=prediction, em=em, f1=f1)
        records.append(row)
        if index % 16 == 0 or index == len(subset):
            print(f"{args.task}: {index}/{len(subset)}", flush=True)
    summary = {arm: {name: float(np.mean([row[arm][name] for row in records])) for name in ("em", "f1")}
               for arm in ("static18", "teacher")}
    result = dict(task=args.task, panel="separate from reserved paired-evaluation questions", count=len(records),
                  reserved_question_ids=len(reserved), excluded_shared_passages=args.task == "SQuAD", source=source,
                  checkpoint_step=step, torch=str(torch.__version__), device=torch.cuda.get_device_name(0),
                  scores=summary, samples=records, prompt_style=args.prompt_style,
                  max_context_tokens=max(len(prompt) for _, prompt, _ in subset))
    suffix = "-plain-four-shot" if first_line else ""
    write_json(out / f"{args.task.lower()}{suffix}.json", result)
    print(json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
