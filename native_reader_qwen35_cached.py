"""Read row-aligned, memory-mapped teacher targets for Qwen distillation."""

from dataclasses import dataclass
from pathlib import Path
from typing import NamedTuple

import numpy as np
import torch


CACHE_FORMAT = "qwen35-cached-top64-v1"


class PackedReader(NamedTuple):
    key_rows: torch.Tensor
    key_columns: torch.Tensor
    query_columns: torch.Tensor
    query_bank_indices: torch.Tensor
    query_offsets: torch.Tensor
    key_offsets: torch.Tensor
    max_queries: int
    max_keys: int
    key_offsets_cpu: torch.Tensor | None = None

    def to(self, device):
        arrays = [array.to(device, non_blocking=True) for array in self[:6]]
        offsets_cpu = self.key_offsets_cpu if self.key_offsets_cpu is not None else self.key_offsets
        return PackedReader(*arrays, self.max_queries, self.max_keys, offsets_cpu)


def global_cache_counts(batches, device, world, *, pack_writer=False):
    input_counts = (batch.reader.key_rows.numel() if pack_writer else batch.tokens.size(0) * (batch.tokens.size(1) - 1)
                    for batch in batches)
    count = torch.tensor((sum(batch.count for batch in batches),
                          sum(input_counts)),
                         device=device, dtype=torch.long)
    if world > 1:
        torch.distributed.all_reduce(count)
    return count.unbind()


@dataclass
class CachedBatch:
    tokens: torch.Tensor
    indices: torch.Tensor
    teacher_ids: torch.Tensor
    teacher_logp: torch.Tensor
    reader: PackedReader | None = None
    loss_group_ends: tuple[int, ...] = ()

    @property
    def count(self):
        return self.indices.numel()

    def to(self, device):
        return CachedBatch(self.tokens.to(device, non_blocking=True).long(),
                           self.indices.to(device, non_blocking=True).long(),
                           self.teacher_ids.to(device, non_blocking=True).long(),
                           self.teacher_logp.to(device, non_blocking=True),
                           self.reader.to(device) if self.reader is not None else None,
                           self.loss_group_ends)


class CacheShard:
    def __init__(self, directory, context):
        def array(name, dtype):
            value = np.load(directory / f"{name}.npy", mmap_mode="r", allow_pickle=False)
            if value.dtype != np.dtype(dtype):
                raise ValueError(f"Invalid dtype for {directory / name}: {value.dtype}")
            return value

        self.tokens = array("tokens", "<i4")
        self.prompt = array("prompt_lengths", "<i4")
        self.valid = valid = array("valid_lengths", "<i4")
        self.offsets = array("row_offsets", "<i8")
        self.ids = array("teacher_ids", "<i4")
        self.logp = array("teacher_logp", "<f4")
        rows = len(self.tokens)
        size = len(self.ids)
        if (not rows or self.tokens.shape != (rows, context + 1)
                or self.prompt.shape != (rows,) or valid.shape != (rows,)
                or self.offsets.shape != (rows + 1,)
                or self.ids.shape != (size, 64) or self.logp.shape != (size, 65)
                or self.offsets[0] != 0 or self.offsets[-1] != size
                or np.any(self.prompt < 1) or np.any(valid > context + 1)
                or np.any(valid <= self.prompt)
                or not np.array_equal(np.diff(self.offsets), valid - self.prompt)):
            raise ValueError(f"Misaligned teacher targets in {directory}")


class CachedBatches:
    def __init__(self, root, context, directories, *, trim_multiple=0, pack_reader=False, loss_group_rows=0):
        if not 0 <= trim_multiple <= context:
            raise ValueError("The cached trim multiple must be between zero and the declared context")
        self.context = context
        self.trim_multiple = trim_multiple
        self.pack_reader = pack_reader
        self.loss_group_rows = loss_group_rows
        self.shards = [CacheShard(Path(root) / directory, context) for directory in directories]
        if not self.shards:
            raise ValueError("A cached distillation split must contain at least one shard")
        self.starts = np.r_[0, np.cumsum([len(shard.tokens) for shard in self.shards])]
        self.epoch = None

    def __len__(self):
        return int(self.starts[-1])

    def train(self, index, batch, world, rank, *, accumulate=1):
        stride = batch * world
        batches_per_epoch = len(self) // (stride * accumulate) * accumulate
        epoch, part = divmod(index, batches_per_epoch)
        if self.epoch != epoch:
            self.order = np.random.default_rng([64944, epoch]).permutation(len(self))
            self.epoch = epoch
        start = part * stride + rank * batch
        return self.batch(self.order[start:start + batch])

    def batch(self, rows, *, pin=True):
        rows = np.asarray(rows, dtype=np.int64)
        if not len(rows) or np.any(rows < 0) or np.any(rows >= len(self)):
            raise IndexError("A cached batch must contain valid rows")
        shard_ids = np.searchsorted(self.starts, rows, side="right") - 1
        local = rows - self.starts[shard_ids]
        selected = [(self.shards[int(shard)], row) for shard, row in zip(shard_ids, local, strict=True)]
        counts = [int(shard.offsets[row + 1] - shard.offsets[row]) for shard, row in selected]
        size = sum(counts)
        context = self.context
        if self.trim_multiple:
            longest = max(int(shard.valid[row]) - 1 for shard, row in selected)
            context = min(context, longest + (-longest % self.trim_multiple))
        tokens = torch.empty((len(rows), context + 1), dtype=torch.int32, pin_memory=pin)
        indices = torch.empty(size, dtype=torch.int32, pin_memory=pin)
        ids = torch.empty((size, 64), dtype=torch.int32, pin_memory=pin)
        logp = torch.empty((size, 65), dtype=torch.float32, pin_memory=pin)
        tokens_np, indices_np, ids_np, logp_np = (tensor.numpy() for tensor in (tokens, indices, ids, logp))
        offset = 0
        for position, ((shard, row), count) in enumerate(zip(selected, counts, strict=True)):
            src = slice(shard.offsets[row], shard.offsets[row + 1])
            dest = slice(offset, offset + count)
            first = position * context + int(shard.prompt[row]) - 1
            tokens_np[position] = shard.tokens[row, :context + 1]
            indices_np[dest] = np.arange(first, first + count, dtype=np.int32)
            ids_np[dest], logp_np[dest] = shard.ids[src], shard.logp[src]
            offset += count
        reader = None
        if self.pack_reader:
            # The supervised queries form the suffix of each row's unpadded KV sequence.
            key_lengths = [int(shard.valid[row]) - 1 for shard, row in selected]
            key_offsets = np.r_[0, np.cumsum(key_lengths)]
            query_columns = (indices_np % context).astype(np.int64)

            def tensor(array):
                array = torch.from_numpy(array)
                return array.pin_memory() if pin else array

            reader = PackedReader(
                tensor(np.repeat(np.arange(len(rows), dtype=np.int64), key_lengths)),
                tensor(np.concatenate([np.arange(length, dtype=np.int64) for length in key_lengths])),
                tensor(query_columns),
                tensor(query_columns + np.repeat(key_offsets[:-1], counts)),
                tensor(np.r_[0, np.cumsum(counts)].astype(np.int32)),
                tensor(key_offsets.astype(np.int32)),
                max(counts), max(key_lengths),
            )
        loss_group_ends = ()
        if 0 < self.loss_group_rows < len(rows):
            offsets = np.r_[0, np.cumsum(counts)]
            loss_group_ends = tuple(int(offsets[min(start + self.loss_group_rows, len(rows))])
                                    for start in range(0, len(rows), self.loss_group_rows))
        return CachedBatch(tokens, indices, ids, logp, reader, loss_group_ends)
