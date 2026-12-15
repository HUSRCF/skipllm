"""Freeze the GSM1k holdout and build genuinely new long replay documents."""

import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import sys
import tempfile

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq


OUT = Path(__file__).resolve().parent
REPO = OUT.parents[1]
RESULTS = OUT.parent
DATA = Path("/data/zhuoxu/datasets")
MATH = DATA / "skipllm-math-cot"
SPLIT = RESULTS / "qwen35-9b-sft-ready-code-final-20261208/split"
MODEL = REPO / "models/Qwen3.5-9B"
BASE = RESULTS / "qwen35-9b-baseline-eval-20261208"
REVISION = "bc09569d09a614b9b530edc7f076fb214ac10493"
SHA = "bf7b848f2badbdcb138d6fbc1f246a1902337ce4c00cc079e4f35baf8ed10764"
WIDTH = 4097
WANT = 10000
SOURCES = ("finemath-4plus", "fineweb-edu")
sys.path[:0] = [str(REPO), str(RESULTS / "qwen35-v4-source-preflight-20261204")]

from public_dedup import grams, has_anchor, similarity
from qwen_math_cot_v2 import make_prompt
from qwen_math_cot_v3 import stem_digest
from qwen_v3_tonight_three_stage import UnifiedTemplateAwareHoldouts, canonical_tokens_v2
from teacher_rollouts import digest, read_jsonl, write_jsonl


def read(path):
    return json.loads(path.read_text())


def write(path, payload):
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n")


def gsm_rows():
    path = OUT / "gsm1k-source/gsm1k.arrow"
    if digest(path) != SHA:
        raise ValueError("GSM1k Arrow file differs from the pinned publisher SHA256")
    with pa.memory_map(str(path)) as source:
        data = pa.ipc.open_stream(source).read_all().to_pylist()
    if len(data) != 1205 or not all(isinstance(r["answer"], int) and r["question"].strip() for r in data):
        raise ValueError("Unexpected GSM1k schema or coverage")
    return data


def stem(row):
    text = row.get("stem") or row.get("question") or row.get("student_prompt") or row["messages"][0]["content"]
    return text.split("\n\nQuestion: ", 1)[-1].removesuffix("\nSolution:").strip()


def records(path):
    with path.open() as stream:
        for line in stream:
            yield json.loads(line)


def prepare_gsm1k():
    rows = gsm_rows()
    tokens = [canonical_tokens_v2(row["question"]) for row in rows]
    exact, canonical, grams13, anchors = (defaultdict(set) for _ in range(4))
    for index, row in enumerate(rows):
        exact[stem_digest(row["question"])].add(index)
        canonical[tokens[index]].add(index)
        for shingle in grams(tokens[index], 13):
            grams13[shingle].add(index)
        for shingle in grams(tokens[index], 8):
            if has_anchor(shingle):
                anchors[shingle].add(index)
    plan = read(SPLIT / "sft-split-plan.json")
    inputs = {"sft_train": SPLIT/"train-sft-top2.jsonl", "sft_subval": SPLIT/"subval-300.jsonl"}
    for path in inputs.values():
        if digest(path) != plan["sha256"][path.name]:
            raise ValueError(f"Changed SFT pool: {path}")
    for group in ("math-primary", "math-canonical-extra", "evalplus", "science"):
        inputs[f"v1_eval_{group}"] = BASE/"panels"/group/"test-prompts.jsonl"
    for version, part in (("registered-v1","pilot"), ("registered-v2","pilot"), ("registered-v2","test")):
        inputs[f"{version}/{part}"] = MATH/version/f"{part}-prompts.jsonl"
    found, sizes, hashes = defaultdict(dict), {}, {}
    for name, path in inputs.items():
        seen = set()
        hashes[name] = digest(path)
        for row in records(path):
            ident = row["id"]
            if ident in seen:
                continue
            seen.add(ident)
            text = stem(row)
            items = canonical_tokens_v2(text)
            matches = {i: "exact" for i in exact.get(stem_digest(text), ())}
            for i in canonical.get(items, ()):
                matches.setdefault(i, "canonical_exact")
            for shingle in grams(items, 13):
                for i in grams13.get(shingle, ()):
                    matches.setdefault(i, "template_stripped_13gram")
            eligible = set()
            for shingle in grams(items, 8):
                eligible.update(anchors.get(shingle, ()))
            for i in eligible - matches.keys():
                if similarity(items, tokens[i]) >= .60:
                    matches[i] = "anchored_8gram_sim60"
            for i, method in matches.items():
                found[i].setdefault(name, {"matched_id": ident, "rule": method})
        sizes[name] = len(seen)
    if sizes["sft_train"] != plan["train_questions"]:
        raise ValueError("The checked training question count differs from the sealed corpus")
    with tempfile.TemporaryDirectory(dir=OUT) as tmp:
        dest = Path(tmp) / "gsm1k"
        dest.mkdir(mode=0o700)
        prompts, keys, stems = [], [], []
        for i, row in enumerate(rows):
            if i in found:
                continue
            ident = f"gsm1k:test:{i}"
            question = row["question"].strip()
            prompts.append(make_prompt({"id": ident, "dataset": "gsm1k", "problem": question,
                                        "question": question}, "test"))
            keys.append({"id": ident, "panel": "gsm1k", "answer": str(row["answer"])})
            stems.append({"id": ident, "question": question})
        write_jsonl(dest/"test-prompts.jsonl", prompts)
        write_jsonl(dest/"test-key.jsonl", keys)
        write_jsonl(dest/"stems.jsonl", stems)
        write_jsonl(dest/"excluded.jsonl", [{"id": f"gsm1k:test:{i}", "matches": found[i]} for i in sorted(found)])
        receipt = {
            "status": "sealed_without_model_evaluation", "source": "ScaleAI/gsm1k", "revision": REVISION,
            "source_sha256": SHA, "canonical_questions": len(rows), "sealed_questions": len(keys),
            "excluded_questions": len(found), "policy": UnifiedTemplateAwareHoldouts.POLICY,
            "input_question_counts": sizes, "input_sha256": hashes,
            "sha256": {p.name: digest(p) for p in dest.iterdir()},
        }
        write(dest/"plan.json", receipt)
        dest.rename(OUT/"gsm1k")
    print(json.dumps(receipt, ensure_ascii=False), flush=True)


def pack(source):
    from transformers import AutoTokenizer
    from qwen_code_rollout import Holdouts as CodeHoldouts
    from qwen_math_cot_v3_expand import Holdouts as MathHoldouts
    from qwen_webinstruct_rollout import PANEL_LOCK, load_protected_indexes

    math = MathHoldouts(MATH, SPLIT)
    public, external = load_protected_indexes(PANEL_LOCK)
    gsm = UnifiedTemplateAwareHoldouts([("GSM1k", {"sha256": SHA}, [r["question"] for r in gsm_rows()])])
    code_path = RESULTS / "qwen35-code-rollout/pilot-2000/inputs/evalplus-dedup.jsonl"
    code = CodeHoldouts(read_jsonl(code_path))
    tok = AutoTokenizer.from_pretrained(MODEL, local_files_only=True)
    pad = tok.convert_tokens_to_ids("<|endoftext|>")
    if source == "finemath-4plus":
        folder = MATH / "sources/v3-expansion/finemath-4plus"
        manifest = folder/"source.json"
    else:
        folder = DATA / "fineweb-edu-score-4-dedup/data"
        manifest = folder.parent/"manifest.json"
    request = WANT + 128
    want_dev = 64 if source == "fineweb-edu" else 0
    train, dev, shards, hashes, docs = [], [], [], set(), set()
    rejected = Counter()
    entries = [(folder / Path(record["name"]).name, record["sha256"]) for record in read(manifest)["files"]]
    extension = OUT/"finemath-sources/extension.json"
    if source == "finemath-4plus" and extension.is_file():
        entries.extend((Path(r["path"]),r["sha256"]) for r in read(extension)["files"])
    for path, expected in entries:
        if digest(path) != expected:
            raise ValueError(f"Changed replay source shard: {path}")
        shards.append({"path": str(path), "sha256": expected})
        for batch in pq.ParquetFile(path).iter_batches(batch_size=256, columns=["text"]):
            approved = []
            for raw in batch.column(0).to_pylist():
                text = (raw or "").strip()
                if len(text) < WIDTH:
                    continue
                signature = hashlib.blake2b(text.encode(), digest_size=16).digest()
                bucket = signature[0]
                if bucket == 1 or signature in docs or (bucket == 0 and len(dev) == want_dev) or (
                    bucket >= 2 and len(train) == request
                ):
                    continue
                docs.add(signature)
                hit = math.overlap(text) or public.match(text) or external.match(text) or gsm.match(text) or code.match(text, {})
                if hit:
                    rejected[str(hit)] += 1
                    continue
                approved.append((text, signature))
            if approved:
                encoded = tok([text for text, _ in approved], add_special_tokens=False, truncation=True,
                              max_length=4*WIDTH)["input_ids"]
                for ids, (_, signature) in zip(encoded, approved, strict=True):
                    dest, limit = (dev, want_dev) if signature[0] == 0 else (train, request)
                    for offset in range(0, len(ids) - WIDTH + 1, WIDTH):
                        if len(dest) == limit:
                            break
                        row = np.array(ids[offset:offset+WIDTH], dtype="<u4")
                        key = hashlib.sha256(row).digest()
                        if pad in row or key in hashes:
                            continue
                        hashes.add(key)
                        dest.append((row, signature.hex()))
                        if signature[0] == 0:
                            break
            if len(train) == request and len(dev) == want_dev:
                break
        print(source, path.name, "train", len(train), "dev", len(dev), flush=True)
        if len(train) == request and len(dev) == want_dev:
            break
    if len(train) < WANT or len(dev) != want_dev:
        raise ValueError(f"Replay supply too small: {source} {len(train)} train, {len(dev)} dev")
    (OUT/"replay-sources").mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=OUT) as tmp:
        dest = Path(tmp) / source
        dest.mkdir()
        for kind, rows in (("train", train), ("dev", dev)):
            with (dest/(kind + ".u32")).open("wb") as stream:
                for row, _ in rows:
                    row.tofile(stream)
            (dest/(kind + "-documents.txt")).write_text("".join(doc + "\n" for _, doc in rows))
        write(dest/"receipt.json", {"source_manifest_sha256": digest(manifest), "shards": shards,
              "train_rows": len(train), "dev_rows": len(dev), "exclusions": dict(rejected),
              "gsm1k_source_sha256": SHA, "sha256": {p.name:digest(p) for p in dest.iterdir()}})
        dest.rename(OUT/"replay-sources"/source)


def assemble():
    sources = OUT/"replay-sources"
    manifests = {source: read(sources/source/"receipt.json") for source in SOURCES}
    for source, receipt in manifests.items():
        for name, checksum in receipt["sha256"].items():
            if digest(sources/source/name) != checksum:
                raise ValueError(f"Changed replay slice: {source}/{name}")
    dev_path = sources/"fineweb-edu/dev.u32"
    dev = np.memmap(dev_path, dtype="<u4", mode="r", shape=(64, WIDTH))
    used = {hashlib.sha256(row).digest() for row in dev}
    with tempfile.TemporaryDirectory(dir=OUT) as tmp:
        bank = Path(tmp)/"replay"
        bank.mkdir()
        with (bank/"fineweb-train-1024.u32").open("wb") as stream, (bank/"replay-documents.txt").open("w") as docs:
            for source, receipt in manifests.items():
                folder = sources/source
                rows = np.memmap(folder/"train.u32", dtype="<u4", mode="r", shape=(receipt["train_rows"], WIDTH))
                kept = 0
                for row, doc in zip(rows, (folder/"train-documents.txt").read_text().splitlines(), strict=True):
                    key = hashlib.sha256(row).digest()
                    if key in used:
                        continue
                    used.add(key)
                    row.tofile(stream)
                    docs.write(f"{source}\t{doc}\t{key.hex()}\n")
                    kept += 1
                    if kept == WANT:
                        break
                if kept != WANT:
                    raise ValueError(f"Replay dedup left only {kept} rows for {source}")
        dev.tofile(bank/"fineweb-dev-1024.u32")
        receipt = {
            "context": 4096, "row_width": WIDTH, "fineweb_train_rows": 2*WANT, "fineweb_dev_rows": 64,
            "replay_sources": dict.fromkeys(SOURCES, WANT), "replay_fineweb_period": 2,
            "source_receipts": manifests, "gsm1k_source_sha256": SHA,
            "sha256": {p.name: digest(p) for p in bank.iterdir()},
        }
        write(bank/"replay-manifest.json", receipt)
        bank.rename(OUT/"replay")
    print("Published", 2*WANT, "unique contiguous 4096-position train windows", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", choices=("gsm1k", "assemble", *SOURCES))
    args = parser.parse_args()
    if args.task == "gsm1k":
        prepare_gsm1k()
    elif args.task == "assemble":
        assemble()
    else:
        pack(args.task)
