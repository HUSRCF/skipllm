"""Score the fixed math fixture once with the original frozen Qwen3.5-4B teacher."""

import argparse
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import torch

from native_reader_qwen35_pilot import configure_delta_kernel, configure_fla_convolution, teacher_terms, write_json
from native_reader_qwen35_pilot_speed import MathProbeBatches, load_text_teacher


@torch.inference_mode()
def score(teacher, rows, indices):
    inputs, labels, _ = rows.read(indices, teacher.embed_tokens.weight.device)
    valid = (labels.flatten() != -100).nonzero(as_tuple=True)[0]
    gold = labels.flatten().index_select(0, valid)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        hidden = teacher(inputs, use_cache=False).last_hidden_state.flatten(0, 1).index_select(0, valid)
        terms = [teacher_terms(h, teacher.embed_tokens.weight, y, 64)
                 for h, y in zip(hidden.split(512), gold.split(512), strict=True)]
    return tuple(torch.cat(parts).cpu().numpy() for parts in zip(*terms, strict=True))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("model", "fixture", "out", "report"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--fla-conv", action="store_true")
    args = parser.parse_args()
    if torch.cuda.device_count() != 1:
        parser.error("Expose a single idle GCD")
    torch.set_num_threads(1)
    fixture = np.load(args.fixture, allow_pickle=False)
    teacher = load_text_teacher(args.model).cuda()
    kernel = configure_delta_kernel(teacher, "native")
    if args.fla_conv:
        configure_fla_convolution(teacher, teacher)
    identity = dict(fixture_sha256=hashlib.sha256(args.fixture.read_bytes()).hexdigest(),
                    checkpoint_index_sha256=hashlib.sha256(
                        (args.model / "model.safetensors.index.json").read_bytes()).hexdigest(),
                    fla_conv=args.fla_conv, torch=str(torch.__version__), kernel=kernel, device=torch.cuda.get_device_name())
    saved = {"identity": json.dumps(identity)}
    summaries = {}
    for part in ("train", "dev"):
        rows = MathProbeBatches(fixture, part)
        counts = (rows.labels != -100).sum(axis=1)
        offsets = np.pad(counts.cumsum(dtype=np.int64), (1, 0))
        tokens = int(offsets[-1])
        ids = np.empty((tokens, 64), dtype=np.int32)
        logp = np.empty((tokens, 65), dtype=np.float32)
        ce = np.empty(tokens, dtype=np.float32)
        order = (np.random.default_rng([64944, 0]).permutation(len(rows.rows)) if part == "train" else
                 np.arange(len(rows.rows)))
        score(teacher, rows, order[:2])
        torch.cuda.synchronize()
        tick = time.perf_counter()
        for start in range(0, len(order), 2):
            pair = order[start:start + 2]
            scored = score(teacher, rows, pair)
            cursor = 0
            for row in pair:
                source = slice(cursor, cursor + counts[row])
                target = slice(offsets[row], offsets[row + 1])
                ids[target], logp[target], ce[target] = (item[source] for item in scored)
                cursor += counts[row]
        elapsed = time.perf_counter() - tick
        saved.update({f"{part}_offsets": offsets, f"{part}_ids": ids, f"{part}_logp": logp, f"{part}_ce": ce})
        summaries[part] = dict(rows=len(order), supervised_tokens=tokens, seconds=elapsed,
                               supervised_tokens_per_second=tokens / elapsed)
    # Recheck two actual training microbatches with the online scoring function.
    online = MathProbeBatches(fixture, "train")
    cached = MathProbeBatches(fixture, "train", teacher_cache=saved)
    picks = np.random.default_rng([64944, 0]).permutation(len(online.rows))
    comparisons = []
    for start in (0, 298):
        pair = picks[start:start + 2]
        recomputed = score(teacher, online, pair)
        stored = [value.cpu().numpy() for value in cached.read(pair, torch.device("cuda"))[3:]]
        comparisons.append([bool(np.array_equal(x, y)) for x, y in zip(recomputed, stored, strict=True)])
    temporary = args.out.with_suffix(".tmp.npz")
    np.savez(temporary, **saved)
    temporary.replace(args.out)
    write_json(args.report, dict(identity=identity, splits=summaries, sample_bitwise_equal=comparisons,
                                 cache_bytes=args.out.stat().st_size))


if __name__ == "__main__":
    main()
