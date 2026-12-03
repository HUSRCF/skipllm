"""Pack a deterministic FineWeb-Edu prefix for native ReaderLM pretraining."""

import argparse
import hashlib
import json
import os
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import tiktoken


ROWS_PER_SHARD = 8192
GPT2_FILES = {
    "vocab.bpe": "https://openaipublic.blob.core.windows.net/gpt-2/encodings/main/vocab.bpe",
    "encoder.json": "https://openaipublic.blob.core.windows.net/gpt-2/encodings/main/encoder.json",
}


def atomic_json(path, value):
    temporary = path.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(value, indent=2) + "\n")
    temporary.replace(path)


def pack(args):
    args.out.mkdir(parents=True, exist_ok=True)
    manifest_path = args.out / "manifest.json"
    original = manifest_path.read_bytes() if manifest_path.exists() else None
    if original is not None and not args.extend:
        raise FileExistsError(manifest_path)
    if original is None and args.extend:
        raise FileNotFoundError(manifest_path)
    cache = args.out / "tokenizer"
    cache.mkdir(exist_ok=True)
    if original is None:
        for filename, url in GPT2_FILES.items():
            key = hashlib.sha1(url.encode()).hexdigest()
            (cache / key).write_bytes((args.tokenizer_dir / filename).read_bytes())
    os.environ["TIKTOKEN_CACHE_DIR"] = str(cache)
    tokenizer = tiktoken.get_encoding("gpt2")
    sizes = np.array([len(tokenizer.decode_single_token_bytes(i)) for i in range(tokenizer.n_vocab)],
                     dtype="<u2")
    sizes[tokenizer.eot_token] = 0
    if original is None:
        sizes.tofile(args.out / "token_bytes.u16")

    source = json.loads((args.corpus / "manifest.json").read_text())
    width = args.context + 1
    carry = {name: [] for name in ("train", "dev", "test")}
    rows = dict.fromkeys(carry, 0)
    target = {"train": args.tokens // args.context // ROWS_PER_SHARD * ROWS_PER_SHARD,
              "dev": args.eval_rows, "test": args.eval_rows}
    limits = {"train": ROWS_PER_SHARD, "dev": args.eval_rows, "test": args.eval_rows}
    meta = {"context": args.context, "row_length": width, "dtype": "<u2",
            "rows_per_shard": ROWS_PER_SHARD, "target_rows": target,
            "tokenizer": tokenizer.name, "vocab": tokenizer.n_vocab, "eos": tokenizer.eot_token,
            "tokenizer_sha256": {name: hashlib.sha256((args.tokenizer_dir / name).read_bytes()).hexdigest()
                                 for name in GPT2_FILES},
            "corpus": {key: source[key] for key in ("repo", "revision")},
            "document_split": "blake2b-128 first byte 0 dev, 1 test, 2–255 train"}
    if original is None:
        atomic_json(manifest_path, meta)
    else:
        base = json.loads(original)
        if (json.loads((args.out / "done.json").read_text())["rows"] != base["target_rows"]
                or {k: v for k, v in base.items() if k != "target_rows"}
                != {k: v for k, v in meta.items() if k != "target_rows"}):
            raise ValueError("Extension must use the complete original corpus, layout and tokenizer")
        if target["train"] < base["target_rows"]["train"]:
            raise ValueError("The extension budget cannot shorten the existing training stream")
        for split in ("dev", "test"):
            rows[split] = target[split] = base["target_rows"][split]
    for shard in source["files"]:
        path = args.corpus / "data" / Path(shard["name"]).name
        for batch in pq.ParquetFile(path).iter_batches(batch_size=1024, columns=["text"]):
            texts, splits = [], []
            for text in batch.column(0).to_pylist():
                text = (text or "").strip()
                if not text:
                    continue
                digest = hashlib.blake2b(text.encode(), digest_size=16).digest()
                split = "dev" if digest[0] == 0 else "test" if digest[0] == 1 else "train"
                if rows[split] < target[split]:
                    texts.append(text)
                    splits.append(split)
            encoded = tokenizer.encode_ordinary_batch(texts, num_threads=args.threads)
            for tokens, split in zip(encoded, splits):
                if rows[split] == target[split]:
                    continue
                pending = carry[split]
                pending.extend(tokens)
                pending.append(tokenizer.eot_token)
                count = limits[split] * width
                while len(pending) >= count and rows[split] < target[split]:
                    index = rows[split] // limits[split]
                    destination = args.out / f"{split}-{index:06d}.u16"
                    temporary = destination.with_suffix(".tmp")
                    packed = np.asarray(pending[:count], dtype="<u2")
                    if destination.exists() and original is not None:
                        if destination.read_bytes() != packed.tobytes():
                            raise ValueError(f"Existing packed shard differed at {destination}")
                    else:
                        packed.tofile(temporary)
                        temporary.replace(destination)
                    del pending[:count]
                    rows[split] += limits[split]
                    if split != "train" or index % 12 == 0:
                        print(f"{split}: {rows[split] * args.context:,} tokens", flush=True)
            if rows == target:
                if original is None:
                    atomic_json(args.out / "done.json", {"rows": rows})
                else:
                    atomic_json(args.out / "extension.json", {"rows": rows,
                                "manifest_sha256": hashlib.sha256(original).hexdigest(),
                                "verified_prefix_rows": base["target_rows"]["train"]})
                return
    raise RuntimeError(f"Corpus exhausted at {rows} with targets {target}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("corpus", "out", "tokenizer-dir"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--context", type=int, default=1024)
    parser.add_argument("--tokens", type=int, default=6_400_000_000)
    parser.add_argument("--eval-rows", type=int, default=512)
    parser.add_argument("--threads", type=int, default=16)
    parser.add_argument("--extend", action="store_true")
    pack(parser.parse_args())


if __name__ == "__main__":
    main()
