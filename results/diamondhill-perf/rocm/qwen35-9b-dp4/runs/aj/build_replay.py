"""Sample aligned prefixes from separate FineWeb documents."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from tokenizers import Tokenizer


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("parquet", type=Path)
    parser.add_argument("tokenizer", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--contexts", nargs="+", type=int, default=(1024, 2048))
    args = parser.parse_args()
    row_width = max(args.contexts) + 1
    tokenizer = Tokenizer.from_file(str(args.tokenizer))
    tokenizer.enable_truncation(max_length=row_width)
    limits = {"train": 256, "dev": 16}
    rows = {split: [] for split in limits}
    identifiers = {split: [] for split in limits}
    for batch in pq.ParquetFile(args.parquet).iter_batches(batch_size=128, columns=["text"]):
        candidates = []
        for raw in batch.column(0).to_pylist():
            text = (raw or "").strip()
            if len(text) < 4000:
                continue
            digest = hashlib.blake2b(text.encode(), digest_size=16).digest()
            split = "dev" if digest[0] == 0 else "train"
            if digest[0] != 1 and len(rows[split]) < limits[split]:
                candidates.append((split, digest.hex(), text))
        tokens = tokenizer.encode_batch([entry[2] for entry in candidates], add_special_tokens=False)
        for (split, digest, _), encoding in zip(candidates, tokens, strict=True):
            if (len(encoding.ids) == row_width and len(rows[split]) < limits[split]
                    and digest not in identifiers[split]):
                rows[split].append(encoding.ids)
                identifiers[split].append(digest)
        if all(len(rows[split]) == count for split, count in limits.items()):
            break
    assert all(len(rows[split]) == count for split, count in limits.items())
    args.out.mkdir(parents=True, exist_ok=True)
    for context in args.contexts:
        target = args.out / str(context)
        target.mkdir()
        for split, values in rows.items():
            # Training's historical filename is shared by all row widths.
            np.asarray(values, dtype="<u4")[:, :context + 1].tofile(target / f"fineweb-{split}-1024.u32")
    (args.out / "replay-sample.json").write_text(json.dumps({
        "parquet": str(args.parquet), "tokenizer_sha256": hashlib.sha256(args.tokenizer.read_bytes()).hexdigest(),
        "rows": limits, "contexts": args.contexts, "document_hashes": identifiers,
    }, indent=2) + "\n")


if __name__ == "__main__":
    main()
