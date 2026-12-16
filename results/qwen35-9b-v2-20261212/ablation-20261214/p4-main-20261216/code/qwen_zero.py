"""Sharded gradient clipping and contiguous ZeRO parameter synchronization."""

import torch
import torch.distributed as dist
from torch.distributed.optim import ZeroRedundancyOptimizer


class AllGatherZeroRedundancyOptimizer(ZeroRedundancyOptimizer):
    """Keep ZeRO's optimizer partition and gather balanced BF16 buckets in place."""

    def __init__(self, *args, **kwargs):
        self._flat_parameter_bucket = None
        self._clip_slots = None
        self._clip_index = None
        super().__init__(*args, **kwargs)

    @property
    def uses_parameter_allgather(self):
        return self._flat_parameter_bucket is not None

    @torch.no_grad()
    def _build_param_buckets(self):
        self._flat_parameter_bucket = None
        super()._build_param_buckets()
        if not self.parameters_as_bucket_view or self._overlap_with_ddp or len(self._buckets) != 1:
            return
        buckets, = self._buckets
        if not all(bucket.is_cuda and bucket.dtype == torch.bfloat16 for bucket in buckets):
            return
        sizes = [bucket.numel() for bucket in buckets]
        width = max(sizes)
        # Keep the ordinary broadcast path when an even gather would inflate the replica.
        # Preserve the stock ownership and optimizer order. Allow at most 64 KiB
        # of extra storage over an eight-GCD BF16 replica for the 9B full update.
        if width - min(sizes) > 1 and not (
            self.world_size == 8 and sum(sizes) == 8_962_200_067 and
            max(sizes)-min(sizes) <= 4096 and
            (self.world_size * width - sum(sizes)) * buckets[0].element_size() <= 65536
        ):
            return

        _, params_by_rank = next(iter(self._device_to_params_per_rank.items()))
        flat = buckets[0].new_empty(self.world_size * width)
        shards = list(flat.split(width))
        for bucket, shard, parameters in zip(buckets, shards, params_by_rank, strict=True):
            shard[:bucket.numel()].copy_(bucket)
            shard[bucket.numel():].zero_()
            offset = 0
            for parameter in parameters:
                if not parameter.requires_grad:
                    continue
                end = offset + parameter.numel()
                if parameter.data_ptr() != bucket[offset:end].data_ptr():
                    raise RuntimeError("ZeRO parameter views do not match their bucket")
                parameter.data = shard[offset:end].view_as(parameter)
                offset = end
            if offset != bucket.numel():
                raise RuntimeError("ZeRO parameter bucket layout has unexpected padding")
        self._flat_parameter_bucket = flat
        self._buckets = [shards]

    def _sync_params(self):
        if not self.uses_parameter_allgather:
            return super()._sync_params()
        dist.all_gather_into_tensor(self._flat_parameter_bucket, self._buckets[0][self.rank],
                                    group=self.process_group)

    @torch.no_grad()
    def clip_grad_norm_(self, parameters, max_norm):
        gradients = [parameter for parameter in parameters if parameter.grad is not None]
        if not gradients:
            raise RuntimeError("The ZeRO replica has no gradients")
        owners = self._param_to_rank
        slots = tuple(i for i, parameter in enumerate(gradients) if owners[parameter] == self.rank)
        owned = [gradients[i] for i in slots]
        device = gradients[0].grad.device
        if slots != self._clip_slots:
            self._clip_index = torch.tensor(slots, device=device, dtype=torch.int64)
            self._clip_slots = slots
        norms = torch.zeros(len(gradients), device=device, dtype=torch.float32)
        if owned:
            owned_norms = torch._foreach_norm([parameter.grad for parameter in owned], 2., dtype=torch.float32)
            norms.index_copy_(0, self._clip_index, torch.stack(owned_norms))
        dist.all_reduce(norms, group=self.process_group)
        norm = torch.linalg.vector_norm(norms)
        if owned:
            torch.nn.utils.clip_grads_with_norm_(owned, max_norm, norm)
        return norm
