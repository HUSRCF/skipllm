"""Pack fixed-length next-token rows from the prepared FineWeb manifests."""

import argparse
import json
from pathlib import Path

import numpy as np
from transformers import AutoTokenizer

from qwen08b_cpt_probe import CORPORA, documents


def pack(corpus, manifest, tokenizer, stream, *, validation, rows, length, seen):
    if rows == 0:
        return 0
    written = 0
    pending = []
    carry = []

    def flush():
        encoded = tokenizer(pending, add_special_tokens=False, return_attention_mask=False)["input_ids"]
        pending.clear()
        for tokens in encoded:
            carry.extend(tokens)
            carry.append(tokenizer.eos_token_id)
        count = min(len(carry) // length, rows - written)
        if count:
            np.asarray(carry[:count * length], dtype="<u4").tofile(stream)
            del carry[:count * length]
        return count

    for digest, text in documents(corpus, manifest, validation=validation):
        if digest in seen:
            continue
        seen.add(digest)
        pending.append(text)
        if len(pending) < 128:
            continue
        written += flush()
        if written == rows:
            return written
    if pending:
        written += flush()
    if written == rows:
        return written
    raise RuntimeError(f"{corpus} exhausted after {written} of {rows} requested rows")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--context", type=int, default=512)
    parser.add_argument("--train-tokens", type=int, default=256_000_000)
    parser.add_argument("--dev-rows", type=int, default=512)
    args = parser.parse_args()
    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    args.out.mkdir(parents=True, exist_ok=True)
    if (args.out / "manifest.json").exists():
        raise FileExistsError(args.out / "manifest.json")
    seen = set()
    meta = {"context": args.context, "row_length": args.context + 1, "dtype": "<u4",
            "document_hash_split": {"dev_first_byte": 0, "heldout_first_byte": 1, "train_min_first_byte": 2},
            "corpora": {}, "splits": {}}
    for split, total in (("train", args.train_tokens // args.context), ("dev", args.dev_rows)):
        name = args.out / f"{split}.u32"
        temporary = name.with_suffix(".tmp")
        with temporary.open("wb") as stream:
            for i, corpus in enumerate(CORPORA):
                path = args.data / corpus
                manifest = json.loads((path / "manifest.json").read_text())
                meta["corpora"][corpus] = {key: manifest[key] for key in ("repo", "revision")}
                rows = total * (i + 1) // len(CORPORA) - total * i // len(CORPORA)
                count = pack(path, manifest, tokenizer, stream, validation=split == "dev",
                             rows=rows, length=args.context + 1, seen=seen)
                print(split, corpus, count, flush=True)
        temporary.replace(name)
        meta["splits"][split] = {"file": name.name, "rows": total}
    temporary = args.out / "manifest.tmp"
    temporary.write_text(json.dumps(meta, indent=2) + "\n")
    temporary.replace(args.out / "manifest.json")


if __name__ == "__main__":
    main()
