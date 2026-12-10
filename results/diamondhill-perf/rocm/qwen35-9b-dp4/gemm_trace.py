"""Collect BF16 GEMM shapes from one real SFT update."""

from collections import defaultdict

import torch
from torch.utils._python_dispatch import TorchDispatchMode


class GemmTrace(TorchDispatchMode):
    def __init__(self, enabled):
        self.enabled = enabled
        self.events = defaultdict(list)

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        kwargs = kwargs or {}
        if func is torch.ops.aten.mm.default and self.enabled():
            left, right = args
            if left.is_cuda and left.dtype == right.dtype == torch.bfloat16:
                start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
                start.record()
                output = func(*args, **kwargs)
                end.record()
                shape = tuple(left.shape), left.stride(), tuple(right.shape), right.stride(), output.stride()
                self.events[shape].append((start, end))
                return output
        return func(*args, **kwargs)

    def summary(self):
        torch.cuda.synchronize()
        return sorted(
            (dict(op="aten.mm.default", left=left, left_stride=ls, right=right, right_stride=rs,
                  out_stride=out_stride, calls=len(events), ms=sum(start.elapsed_time(end) for start, end in events))
             for (left, ls, right, rs, out_stride), events in self.events.items()),
            key=lambda row: row["ms"], reverse=True,
        )
