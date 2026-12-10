"""Use one in-place RCCL all-gather for the four ZeRO parameter shards."""

from contextlib import contextmanager
from unittest.mock import patch

import torch
import torch.distributed as dist


@contextmanager
def allgather_scope():
    from torch.distributed.optim import ZeroRedundancyOptimizer

    build = ZeroRedundancyOptimizer._build_param_buckets
    records = []

    @torch.no_grad()
    def build_flat(optimizer):
        build(optimizer)
        if (not optimizer.parameters_as_bucket_view or optimizer._overlap_with_ddp
                or len(optimizer._buckets) != 1):
            raise ValueError("The ZeRO all-gather probe expects one coalesced device per rank")
        buckets, = optimizer._buckets
        _, parameters_by_rank = next(iter(optimizer._device_to_params_per_rank.items()))
        sizes = [bucket.numel() for bucket in buckets]
        width = max(sizes)
        flat = buckets[0].new_empty(optimizer.world_size * width)
        shards = list(flat.split(width))
        for old, shard, parameters in zip(buckets, shards, parameters_by_rank, strict=True):
            shard[:old.numel()].copy_(old)
            shard[old.numel():].zero_()
            offset = 0
            for parameter in parameters:
                if not parameter.requires_grad:
                    continue
                end = offset + parameter.numel()
                if parameter.data_ptr() != old[offset:end].data_ptr():
                    raise ValueError("ZeRO parameter bucket order changed")
                parameter.data = shard[offset:end].view_as(parameter)
                offset = end
            if offset != old.numel():
                raise ValueError("ZeRO bucket has unrecognized padding")
        optimizer._probe_flat_param_buffer = flat
        optimizer._buckets = [shards]
        records.append({"shard_elements": sizes, "padding_elements": flat.numel() - sum(sizes),
                        "dtype": str(flat.dtype), "calls": 0})

    def sync_flat(optimizer):
        flat = optimizer._probe_flat_param_buffer
        local_shard = optimizer._buckets[0][optimizer.rank]
        dist.all_gather_into_tensor(flat, local_shard, group=optimizer.process_group)
        records[-1]["calls"] += 1

    with (patch.object(ZeroRedundancyOptimizer, "_build_param_buckets", build_flat),
          patch.object(ZeroRedundancyOptimizer, "_sync_params", sync_flat)):
        yield records
