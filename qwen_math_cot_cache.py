"""Score verified Qwen CoT traces into row-aligned, memory-mapped teacher targets."""

import argparse
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import torch
from torch.nn import functional as F
from transformers import AutoTokenizer, Qwen3_5ForConditionalGeneration

from native_reader_qwen35_cached import CACHE_FORMAT, CachedBatches
from native_reader_qwen35_pilot import configure_delta_kernel, configure_fla_convolution, write_json
from qwen_math_cot_sft import IM_END_ID, encode_cot_trace


def digest(path):
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def encode(path, tokenizer, context, *, training):
    if tokenizer.convert_tokens_to_ids("<|im_end|>") != IM_END_ID:
        raise ValueError("Unexpected Qwen3.5 assistant stop token")
    rows, seen, rejected = [], set(), 0
    with path.open() as stream:
        for line in stream:
            row = json.loads(line)
            partition = row["partition"]
            if partition not in ("train", "pilot", "subval", "dev") or (training and partition != "train"):
                raise ValueError("Use verified training and development traces outside the sealed test")
            identity = (row["id"], row.get("sample", 0))
            if identity in seen:
                raise ValueError(f"Repeated trace: {identity}")
            seen.add(identity)
            answer = row["completion"]
            if not answer.strip():
                raise ValueError(f"Missing completion: {identity}")
            messages = row.get("messages")
            if messages is None:
                content = row["student_prompt"].rstrip().removesuffix("\nSolution:")
                messages = [{"role": "user", "content": content}]
            prompt_ids, answer_ids = encode_cot_trace(tokenizer, messages, answer)
            tokens, boundary = prompt_ids + answer_ids, len(prompt_ids)
            if len(tokens) > context + 1:
                rejected += 1
            else:
                rows.append((identity, tokens, boundary))
    if not rows:
        raise ValueError(f"No traces fit the requested context in {path}")
    return rows, rejected


def grouped_teacher_logp(logits):
    values, ids = logits.topk(64, sorted=True)
    maximum = values[:, :1].float()
    shifted = logits.float().sub_(maximum)
    normalizer = shifted.logsumexp(1)
    top = values.float() - maximum - normalizer[:, None]
    shifted.scatter_(1, ids, -torch.inf)
    tail = shifted.logsumexp(1) - normalizer
    return ids.int(), torch.cat((top, tail[:, None]), dim=1)


def score_shard(rows, teacher, weight, args, out, pad):
    out.mkdir()
    context, size = args.context, len(rows)
    tokens = np.full((size, context + 1), pad, dtype="<i4")
    prompt = np.asarray([p for _, _, p in rows], dtype="<i4")
    valid = np.asarray([len(row) for _, row, _ in rows], dtype="<i4")
    for i, (_, row, _) in enumerate(rows):
        tokens[i, :len(row)] = row
    offsets = np.r_[0, np.cumsum(valid - prompt, dtype=np.int64)].astype("<i8", copy=False)
    for name, value in (("tokens", tokens), ("prompt_lengths", prompt), ("valid_lengths", valid),
                        ("row_offsets", offsets)):
        np.save(out / f"{name}.npy", value, allow_pickle=False)
    ids_out = np.lib.format.open_memmap(out / "teacher_ids.npy", mode="w+", dtype="<i4",
                                       shape=(int(offsets[-1]), 64))
    logp_out = np.lib.format.open_memmap(out / "teacher_logp.npy", mode="w+", dtype="<f4",
                                        shape=(int(offsets[-1]), 65))
    start_time = time.monotonic()
    prefill_tokens = 0
    for start in range(0, size, args.batch):
        stop = min(start + args.batch, size)
        width = int(valid[start:stop].max()) - 1
        prefill_tokens += (stop - start) * width
        inputs = torch.as_tensor(tokens[start:stop, :width].astype(np.int64), device=args.device)
        hidden = teacher(inputs, use_cache=False).last_hidden_state
        row_positions = np.repeat(np.arange(stop - start), valid[start:stop] - prompt[start:stop])
        col_positions = np.concatenate([np.arange(p - 1, v - 1) for p, v in
                                        zip(prompt[start:stop], valid[start:stop], strict=True)])
        selected = hidden[torch.as_tensor(row_positions, device=args.device),
                          torch.as_tensor(col_positions, device=args.device)]
        for offset in range(0, len(selected), args.projection_chunk):
            pack = selected[offset:offset + args.projection_chunk]
            logits = F.linear(pack, weight)
            ids, logp = grouped_teacher_logp(logits)
            first = offsets[start] + offset
            dest = slice(first, first + len(pack))
            ids_out[dest], logp_out[dest] = ids.cpu().numpy(), logp.cpu().numpy()
            if not np.isfinite(logp_out[dest]).all() or not np.allclose(
                    np.exp(logp_out[dest]).sum(1), 1, rtol=0, atol=2e-6):
                raise FloatingPointError(f"Unnormalized teacher targets at {out}, offset {first}")
        del hidden, selected, inputs
    ids_out.flush()
    logp_out.flush()
    return {"rows": size, "targets": int(offsets[-1]), "prefill_tokens": prefill_tokens,
            "seconds": time.monotonic() - start_time}


@torch.inference_mode()
def audit_cache(source, args):
    manifest = json.loads((args.out / "manifest.json").read_text())
    for split, expected in manifest["source_sha256"].items():
        if digest(getattr(args, split)) != expected:
            raise ValueError("The scoring input changed since the cache was produced")
    dev = CachedBatches(args.out, manifest["context"], manifest["splits"]["dev"], trim_multiple=1)
    batch = dev.batch(np.arange(min(args.batch, len(dev)))).to(args.device)
    width = batch.tokens.size(1) - 1
    count = min(8, int((batch.indices < width).sum()))
    positions = batch.indices[:count]
    logits = source(input_ids=batch.tokens[:, :-1], logits_to_keep=positions, use_cache=False).logits[0].double()
    norm = logits.logsumexp(1)
    stored_ids = batch.teacher_ids[:count]
    selected = logits.gather(1, stored_ids)
    cutoff = logits.topk(64, dim=1).values[:, -1]
    selected_below_cutoff = float((cutoff - selected.min(1).values).clamp_min(0).max())
    logits.scatter_(1, stored_ids, -torch.inf)
    reference = torch.cat((selected - norm[:, None], (logits.logsumexp(1) - norm)[:, None]), dim=1)
    delta = (reference - batch.teacher_logp[:count]).abs()
    return {"targets": count, "prefill_width": width, "batch_rows": int(batch.tokens.size(0)),
            "top_logp_max_abs_delta": float(delta[:, :-1].max()), "tail_logp_max_abs_delta": float(delta[:, -1].max()),
            "stored_topk_max_below_reference_cutoff": selected_below_cutoff}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--teacher", type=Path, required=True)
    parser.add_argument("--student-tokenizer", type=Path, required=True)
    parser.add_argument("--train", type=Path, required=True)
    parser.add_argument("--dev", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--context", type=int, default=512)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--projection-chunk", type=int, default=1024)
    parser.add_argument("--shard-rows", type=int, default=512)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--audit-existing", action="store_true", help="Replay the first dev positions with the original head")
    args = parser.parse_args()
    if min(args.context, args.batch, args.projection_chunk, args.shard_rows) <= 0:
        parser.error("Context, batches and shards must be positive")
    if torch.device(args.device).type != "cuda" or not torch.cuda.is_available():
        parser.error("Select a GPU for BF16 teacher scoring")
    teacher_hash = digest(args.teacher / "tokenizer.json")
    if teacher_hash != digest(args.student_tokenizer / "tokenizer.json"):
        raise ValueError("The teacher and student tokenizer files differ")
    tokenizer = AutoTokenizer.from_pretrained(args.teacher, local_files_only=True)
    student = AutoTokenizer.from_pretrained(args.student_tokenizer, local_files_only=True)
    if (tokenizer.eos_token_id, tokenizer.pad_token_id) != (student.eos_token_id, student.pad_token_id):
        raise ValueError("The teacher and student sequence delimiters differ")
    splits = {part: encode(getattr(args, part), tokenizer, args.context, training=part == "train")
              for part in ("train", "dev")}
    train_ids, dev_ids = ({key[0] for key, _, _ in splits[part][0]} for part in ("train", "dev"))
    if train_ids & dev_ids:
        raise ValueError("A question appears in both train and development traces")
    if not args.audit_existing:
        args.out.mkdir(parents=True)
    start = time.monotonic()
    source = Qwen3_5ForConditionalGeneration.from_pretrained(
        args.teacher, local_files_only=True, dtype=torch.bfloat16, attn_implementation="sdpa").eval()
    teacher = source.model.language_model
    kernel = configure_delta_kernel(teacher, "native")
    configure_fla_convolution(teacher, torch.nn.Identity())
    output = source.get_output_embeddings()
    teacher.to(args.device)
    output.to(args.device)
    if args.audit_existing:
        report = audit_cache(source, args)
        write_json(args.out / "teacher-audit.json", report)
        print(json.dumps(report, allow_nan=False), flush=True)
        return
    weight = output.weight
    manifest = {"format": CACHE_FORMAT, "context": args.context, "splits": {},
                "prompt_encoding": "qwen35-chat-no-thinking",
                "tokenizer_sha256": teacher_hash, "teacher_config_sha256": digest(args.teacher / "config.json"),
                "eos": IM_END_ID, "pad": tokenizer.pad_token_id,
                "source_sha256": {k: digest(getattr(args, k)) for k in splits}}
    report = {"teacher": str(args.teacher), "kernel": kernel, "model_load_seconds": time.monotonic() - start,
              "splits": {}}
    with torch.inference_mode():
        for split, (rows, skipped) in splits.items():
            manifest["splits"][split] = []
            report["splits"][split] = {"overlength_rows": skipped, "shards": []}
            for offset in range(0, len(rows), args.shard_rows):
                name = f"{split}-{offset // args.shard_rows:03d}"
                scored = score_shard(rows[offset:offset + args.shard_rows], teacher, weight,
                                     args, args.out / name, tokenizer.pad_token_id)
                report["splits"][split]["shards"].append(scored)
                manifest["splits"][split].append(name)
                print(json.dumps({"shard": name, **scored}, allow_nan=False), flush=True)
    report["peak_reserved_gib"] = torch.cuda.max_memory_reserved() / 2**30
    write_json(args.out / "scoring.json", report)
    write_json(args.out / "manifest.json", manifest)


if __name__ == "__main__":
    main()
