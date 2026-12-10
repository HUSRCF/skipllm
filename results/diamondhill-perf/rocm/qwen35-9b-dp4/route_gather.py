"""Move the route-target gather ahead of oracle interleaved Reader work."""

from functools import wraps

import torch
import torch.distributed as dist


class RouteTargetGather:
    def __init__(self, reference):
        self.reference = reference
        self.sizes = None
        self.pending = None
        self.early_calls = 0
        self.late_calls = 0

    def begin_batch(self, sizes=None):
        if self.pending is not None:
            raise RuntimeError("The preceding microbatch did not consume its route-target gather")
        self.sizes = sizes

    @staticmethod
    def _start(delta, sizes):
        width = max(sizes)
        padded = delta.new_zeros(width)
        padded[:delta.numel()].copy_(delta)
        received = delta.new_empty(len(sizes) * width)
        work = dist.all_gather_into_tensor(received, padded, async_op=True)
        return work, received.view(len(sizes), width), padded

    def forward_hook(self, _model, args, kwargs):
        prepare = kwargs.get("prepare_oracle_kl")
        if prepare is None or self.sizes is None or max(self.sizes, default=0) == 0:
            return

        @wraps(prepare)
        def early_prepare(*inputs, **options):
            delta = prepare(*inputs, **options)
            if delta.numel() != self.sizes[dist.get_rank()]:
                raise ValueError("Oracle route-target count differs from the scheduled microbatch")
            self.pending = self._start(delta, self.sizes)
            self.early_calls += 1
            return delta

        return args, {**kwargs, "prepare_oracle_kl": early_prepare}

    def gather(self, delta, world, device, *, sizes=None):
        if world <= 1 or self.sizes is None or sizes is None:
            return self.reference(delta, world, device, sizes=sizes)
        if sizes != self.sizes or len(sizes) != world or sizes[dist.get_rank()] != delta.numel():
            raise ValueError("Route-target gather does not match the scheduled microbatch")
        if not max(sizes):
            return delta
        if self.pending is None:
            self.pending = self._start(delta, sizes)
            self.late_calls += 1
        work, received, _send_buffer = self.pending
        # The work handle and both buffers live until this stream has joined the gather.
        work.wait()
        self.pending = None
        return torch.cat([row[:size] for row, size in zip(received, sizes, strict=True)])
