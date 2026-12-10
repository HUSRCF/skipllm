"""Measure clipping only the gradients that the local ZeRO rank will consume."""

from contextlib import contextmanager
from functools import wraps
from unittest.mock import patch

import torch
import torch.distributed as dist


@contextmanager
def shard_clip_scope(sft):
    from torch.distributed.optim import ZeroRedundancyOptimizer

    initialize = ZeroRedundancyOptimizer.__init__
    optimizer = None
    index = None
    last_slots = None
    report = {"steps": []}

    @wraps(initialize)
    def capture_zero(self, *args, **kwargs):
        nonlocal optimizer
        initialize(self, *args, **kwargs)
        if optimizer is not None or self._overlap_with_ddp or self.world_size < 2:
            raise RuntimeError("The clipping probe requires one ordinary multi-rank ZeRO optimizer")
        optimizer = self

    @torch.no_grad()
    def clip(parameters, max_norm):
        nonlocal index, last_slots
        grads = [p for p in parameters if p.grad is not None]
        owners = optimizer._param_to_rank
        slots = tuple(i for i, p in enumerate(grads) if owners[p] == optimizer.rank)
        local = [grads[i] for i in slots]
        if not grads:
            raise RuntimeError("Expected gradients on the ZeRO replica")
        gpu = grads[0].grad.device
        if slots != last_slots:
            index = torch.tensor(slots, dtype=torch.int64, device=gpu)
            last_slots = slots
        norms = torch.zeros(len(grads), device=gpu, dtype=torch.float32)
        if local:
            own_norms = torch._foreach_norm([p.grad for p in local], 2., dtype=torch.float32)
            norms.index_copy_(0, index, torch.stack(own_norms))
        dist.all_reduce(norms, group=optimizer.process_group)
        if not report["steps"]:
            expected = torch.stack(torch._foreach_norm([p.grad for p in grads], 2., dtype=torch.float32))
            report["first_norm_vector_bitwise_equal"] = torch.equal(norms.view(torch.int32),
                                                                    expected.view(torch.int32))
            if not report["first_norm_vector_bitwise_equal"]:
                raise RuntimeError("Owned gradient norms did not reconstruct the replicated norm vector")
        grad_norm = torch.linalg.vector_norm(norms)
        if local:
            torch.nn.utils.clip_grads_with_norm_(local, max_norm, grad_norm)
        report["steps"].append(dict(parameters=len(grads), local_parameters=len(local),
                                    elements=sum(p.numel() for p in grads),
                                    local_elements=sum(p.numel() for p in local)))
        return grad_norm

    with (patch.object(ZeroRedundancyOptimizer, "__init__", capture_zero),
          patch.object(sft, "clip_bf16_grad_norm", clip)):
        yield report
