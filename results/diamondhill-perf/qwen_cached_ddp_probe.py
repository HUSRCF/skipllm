"""Build a mmap mock fixture and compare cached DDP with serialized updates."""

import argparse
from contextlib import nullcontext
from copy import deepcopy
import json
import os
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
import torch.distributed as dist
from torch import nn
from torch.nn.parallel import DistributedDataParallel

from native_reader_qwen35_cached import CACHE_FORMAT, CachedBatch, CachedBatches, global_cache_counts
from native_reader_qwen35_pilot import loss_batch


def make_fixture(source, output):
    with np.load(source, allow_pickle=False) as batch:
        output.mkdir()
        lengths = batch["valid_lengths"] - batch["prompt_lengths"]
        offsets = np.r_[0, np.cumsum(lengths)]
        # Duplicate only the synthetic train rows so B8 can exercise one full batch per rank.
        splits = {"train": ["train-0", "train-1"], "dev": ["dev-0"]}
        for name in (*splits["train"], *splits["dev"]):
            shard = output / name
            shard.mkdir()
            for key in ("tokens", "prompt_lengths", "valid_lengths", "teacher_ids", "teacher_logp"):
                np.save(shard / f"{key}.npy", batch[key], allow_pickle=False)
            np.save(shard / "row_offsets.npy", offsets.astype("<i8"), allow_pickle=False)
        (output / "manifest.json").write_text(json.dumps(
            {"format": CACHE_FORMAT, "context": batch["tokens"].shape[1] - 1, "splits": splits},
            indent=2) + "\n")


class TinyStudent(nn.Module):
    def __init__(self, dual):
        super().__init__()
        self.reader = nn.Module()
        self.reader.embed = nn.Embedding(128, 32)
        self.deep = nn.Linear(32, 32)
        if dual:
            self.short = nn.Linear(32, 32)
            self.route = nn.Linear(32, 1)

    def forward(self, tokens, *, dual):
        hidden = self.reader.embed(tokens)
        return self.deep(hidden), self.short(hidden) if dual else None, self.route(hidden).squeeze(-1) if dual else None


def tiny_batch(batch, device):
    batch = batch.to(device)
    ids = torch.arange(64, device=device).expand(batch.count, -1).contiguous()
    return CachedBatch(batch.tokens.remainder(128), batch.indices, ids, batch.teacher_logp)


def compare(train, device, rank, world, dual):
    torch.manual_seed(379)
    base = TinyStudent(dual).to(device)
    model = DistributedDataParallel(base, device_ids=[device.index])
    reference = deepcopy(base)
    args = SimpleNamespace(route_objective="teacher-boundary", route_deep_rate=.31,
                           vocab_checkpoint=False, joint_vocab=True, chunk=512, kl_direction="student-teacher")
    panels = [[tiny_batch(train.train(micro, 2, world, peer), device) for micro in range(2)]
              for peer in range(world)]
    local_counts = [sum(batch.count for batch in group) for group in panels]
    counts, input_count = global_cache_counts(panels[rank], device, world)
    assert int(input_count) == sum(batch.tokens.size(0) * (batch.tokens.size(1) - 1)
                                   for group in panels for batch in group)
    assert int(counts) == sum(local_counts) and len(set(local_counts)) > 1
    assert any(len({batch.count for batch in group}) > 1 for group in panels)
    for micro, batch in enumerate(panels[rank]):
        with model.no_sync() if micro == 0 else nullcontext():
            loss, _, scores, delta = loss_batch(model, base, None, batch.tokens, args, .25,
                                                training=True, dual=dual, cached=batch)
            if dual:
                assert scores.numel() == delta.numel() == batch.count
            (loss * (batch.count * world / counts)).backward()
    for batches in panels:
        for batch in batches:
            loss, _, _, _ = loss_batch(reference, reference, None, batch.tokens, args, .25,
                                       training=True, dual=dual, cached=batch)
            (loss * (batch.count / counts)).backward()
    max_abs = 0.
    relative = {}
    for (name, p), ref in zip(base.named_parameters(), reference.parameters(), strict=True):
        error = p.grad - ref.grad
        relative[name] = float(error.norm() / ref.grad.norm())
        max_abs = max(max_abs, float(error.abs().max()))
        torch.testing.assert_close(p.grad, ref.grad, atol=2e-7, rtol=3e-5)
    return {"dual": dual, "rank_counts": local_counts, "global_count": int(counts),
            "global_input_slots": int(input_count),
            "rank_context_widths": [[batch.tokens.size(1) - 1 for batch in group] for group in panels],
            "max_abs_gradient_difference": max_abs, "per_parameter_relative_l2": relative}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fixture", required=True, type=Path)
    parser.add_argument("--from-mock", type=Path)
    parser.add_argument("--trim-multiple", type=int, default=0)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    if args.from_mock:
        make_fixture(args.from_mock, args.fixture)
        return
    rank, local, world = (int(os.environ[key]) for key in ("RANK", "LOCAL_RANK", "WORLD_SIZE"))
    if world != 2 or args.out is None:
        parser.error("Run the gradient audit with two ranks and --out")
    torch.set_num_threads(1)
    device = torch.device("cuda", local)
    torch.cuda.set_device(device)
    dist.init_process_group("nccl", device_id=device)
    manifest = json.loads((args.fixture / "manifest.json").read_text())
    train = CachedBatches(args.fixture, manifest["context"], manifest["splits"]["train"],
                          trim_multiple=args.trim_multiple)
    data = [compare(train, device, rank, world, dual) for dual in (False, True)]
    if rank == 0:
        args.out.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    dist.barrier()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
