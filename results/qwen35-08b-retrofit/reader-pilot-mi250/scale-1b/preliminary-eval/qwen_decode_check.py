"""Check whether chat repetition survives cache-free decoding and a plain prompt."""

import json
from pathlib import Path

import torch

from native_reader_qwen35_pilot import write_json
from native_reader_qwen35_scale_eval import answer, answer_metrics
from qwen_fixed_dev import load_fixed18, qa_panel


@torch.inference_mode()
def no_cache(model, prompt, eos, steps):
    tokens = list(prompt)
    generated = []
    with torch.autocast("cuda", dtype=torch.bfloat16):
        for _ in range(steps):
            deep, _, _ = model(torch.tensor([tokens], device="cuda"), dual=False)
            logits = model.reader.logits(deep[:, -1:])
            token = int(logits.argmax(-1).item())
            generated.append(token)
            if token in eos:
                break
            tokens.append(token)
    return generated


def main():
    out = Path(__file__).resolve().parent
    model, _, tokenizer, _, _, _, step = load_fixed18(out)
    panel, _, source = qa_panel(out / "qa", tokenizer, "SQuAD")
    data = json.loads((out / "qa" / source["file"]).read_text())["data"]
    raw_prompts = {
        q["id"]: f"Passage: {para['context']}\nQuestion: {q['question']}\nAnswer:"
        for article in data for para in article["paragraphs"] for q in para["qas"]
    }
    eos = {tokenizer.eos_token_id, tokenizer.convert_tokens_to_ids("<|im_end|>"),
           tokenizer.convert_tokens_to_ids("<|endoftext|>")}
    records = []
    for identifier, prompt, gold in panel[:16]:
        cached, *_ = answer(model, prompt, None, eos, 8)
        replay = no_cache(model, prompt, eos, 8)
        raw = tokenizer.encode(raw_prompts[identifier], add_special_tokens=False)
        plain, *_ = answer(model, raw, None, eos, 24)
        decoded = tokenizer.decode(plain, skip_special_tokens=True).strip()
        first_line = decoded.splitlines()[0] if decoded else ""
        exact, f1 = answer_metrics(first_line, gold)
        records.append(dict(id=identifier, same_tokens=cached == replay, first_token_match=cached[0] == replay[0],
                            cached=tokenizer.decode(cached, skip_special_tokens=True),
                            uncached=tokenizer.decode(replay, skip_special_tokens=True), plain_text=decoded,
                            plain_first_line_em=exact, plain_first_line_f1=f1))
    report = dict(checkpoint_step=step, task="SQuAD preliminary panel", count=len(records),
                  cache_exact=sum(row["same_tokens"] for row in records),
                  cache_first_token_matches=sum(row["first_token_match"] for row in records),
                  uncached_think_prefix=sum(row["uncached"].lstrip().startswith("<think>") for row in records),
                  plain_first_line_correct=sum(row["plain_first_line_em"] for row in records),
                  plain_first_line_f1=sum(row["plain_first_line_f1"] for row in records)/len(records), samples=records)
    write_json(out / "decode-check.json", report)
    print(json.dumps({key: value for key, value in report.items() if key != "samples"}), flush=True)


if __name__ == "__main__":
    main()
