"""Test FP32 reduce-scatter and pipelined AdamW parameter gathers in DDP."""

import torch
import torch.distributed as dist
from torch.optim import AdamW


class BucketUpdate:
    def __init__(self, bucket, rank, world):
        self.parameters = bucket.parameters()
        buffer = bucket.buffer()
        if buffer.dtype != torch.float32 or any(not p.is_contiguous() for p in self.parameters):
            raise ValueError("The probe expects contiguous FP32 master weights and gradients")
        self.shard_size = (buffer.numel() + world - 1) // world
        self.full = buffer.new_empty(self.shard_size * world)
        self.padded = (buffer.new_zeros(self.full.shape)
                       if self.full.numel() != buffer.numel() else None)
        self.gradient = buffer.new_empty(self.shard_size)
        self.weight = torch.zeros_like(self.gradient)
        self.parts = {}
        groups = {0.1: [], 0.0: []}
        cursor = 0
        for parameter in self.parameters:
            size = parameter.numel()
            left = max(rank * self.shard_size, cursor)
            right = min((rank + 1) * self.shard_size, cursor + size)
            if right > left:
                own = slice(left - rank * self.shard_size, right - rank * self.shard_size)
                self.weight[own].copy_(parameter.flatten()[left - cursor:right - cursor])
                shard = torch.nn.Parameter(self.weight[own])
                shard.grad = self.gradient[own]
                self.parts[shard] = own
                groups[0.1 if parameter.ndim > 1 else 0.0].append(shard)
            cursor += size
        if cursor != buffer.numel():
            raise ValueError("The ordered parameter views do not cover the DDP bucket")
        self.optimizer = (AdamW([{"params": params, "weight_decay": decay}
                                 for decay, params in groups.items() if params],
                                betas=(0.9, 0.95), fused=True) if self.parts else None)

    def scatter(self, buffer, world):
        source = buffer
        if self.padded is not None:
            self.padded[:buffer.numel()].copy_(buffer)
            source = self.padded
        source.div_(world)
        return dist.reduce_scatter_tensor(self.gradient, source, async_op=True)

    def gather(self, shard):
        return dist.all_gather_into_tensor(self.full, shard, async_op=True)

    def gather_weights(self, direct):
        if (direct and len(self.parameters) == 1
                and self.parameters[0].numel() == self.full.numel()):
            destination = self.parameters[0].detach().view(-1)
            return dist.all_gather_into_tensor(destination, self.weight, async_op=True), True
        return self.gather(self.weight), False

    def views(self):
        tensors = self.full[:sum(p.numel() for p in self.parameters)].split(
            [p.numel() for p in self.parameters])
        return [tensor.view_as(p) for tensor, p in zip(tensors, self.parameters)]

    def update(self, lr):
        if self.optimizer is None:
            return
        for group in self.optimizer.param_groups:
            group["lr"] = lr
        self.optimizer.step()

    def state_shard(self, key):
        result = torch.zeros_like(self.weight)
        for parameter, selection in self.parts.items():
            result[selection].copy_(self.optimizer.state[parameter][key])
        return result


class ShardedUpdate:
    def __init__(self, schedule):
        self.schedule = schedule
        self.buckets = {}
        self.pending = {}
        self.copy_stream = None
        self.direct_gathers = 0

    @torch.no_grad()
    def scatter(self, bucket):
        index = bucket.index()
        parameters = bucket.parameters()
        if index not in self.buckets:
            self.buckets[index] = BucketUpdate(bucket, dist.get_rank(), dist.get_world_size())
        update = self.buckets[index]
        if index in self.pending or [id(p) for p in parameters] != [id(p) for p in update.parameters]:
            raise RuntimeError("DDP reordered or repeated a gradient bucket")
        self.pending[index] = update.scatter(bucket.buffer(), dist.get_world_size())

    @torch.no_grad()
    def clip(self, parameters, max_norm):
        covered = {id(p) for bucket in self.buckets.values() for p in bucket.parameters}
        if covered != {id(p) for p in parameters} or self.pending.keys() != self.buckets.keys():
            raise RuntimeError("The reduce-scatter must cover every parameter once per update")
        for work in self.pending.values():
            work.wait()
        self.pending.clear()
        gradients = [bucket.gradient for bucket in self.buckets.values()]
        # All-padding entries are zero, including after AdamW and reconstruction.
        local = torch.linalg.vector_norm(torch.stack(torch._foreach_norm(gradients, 2))).square_()
        dist.all_reduce(local)
        norm = local.sqrt_()
        torch._foreach_mul_(gradients, (max_norm / (norm + 1e-6)).clamp_max_(1.0))
        return norm

    @torch.no_grad()
    def step(self, optimizer):
        lr = optimizer.param_groups[0]["lr"]
        # Bucket order is identical on all ranks. Update the tied embedding first.
        ordered = sorted(self.buckets.values(), key=lambda bucket: -bucket.shard_size)
        direct_step = self.schedule == "overlap-direct" or (
            self.schedule == "overlap-direct-abba" and (optimizer.updates - 1) % 4 in (1, 2))
        if direct_step:
            if self.copy_stream is None:
                self.copy_stream = torch.cuda.Stream()
            origin = torch.cuda.current_stream()
            for bucket in ordered:
                bucket.update(lr)
                work, direct = bucket.gather_weights(direct=True)
                self.direct_gathers += int(direct)
                with torch.cuda.stream(self.copy_stream):
                    work.wait()
                    if not direct:
                        torch._foreach_copy_(bucket.parameters, bucket.views())
            origin.wait_stream(self.copy_stream)
            return
        overlap = self.schedule in ("overlap", "overlap-direct-abba")
        if self.schedule == "abba":
            overlap = (optimizer.updates - 1) % 4 in (1, 2)
        if overlap:
            gathers = []
            for bucket in ordered:
                bucket.update(lr)
                gathers.append(bucket.gather(bucket.weight))
        else:
            for bucket in ordered:
                bucket.update(lr)
            gathers = [bucket.gather(bucket.weight) for bucket in ordered]
        for bucket, work in zip(ordered, gathers):
            work.wait()
            torch._foreach_copy_(bucket.parameters, bucket.views())

    @torch.no_grad()
    def gathered(self, key):
        result = {}
        for bucket in self.buckets.values():
            shard = bucket.gradient if key == "gradient" else bucket.state_shard(key)
            bucket.gather(shard).wait()
            result.update((p, value.clone()) for p, value in zip(bucket.parameters, bucket.views()))
        return result

    def gather_gradients(self, parameters):
        gradients = self.gathered("gradient")
        return [gradients[p] for p in parameters]

    def gather_moments(self, parameters):
        first, second = self.gathered("exp_avg"), self.gathered("exp_avg_sq")
        return {p: {"exp_avg": first[p], "exp_avg_sq": second[p]} for p in parameters}


def scatter_hook(state, bucket: dist.GradBucket) -> torch.futures.Future[torch.Tensor]:
    state.scatter(bucket)
    # DDP retains local buckets for accumulation. The shard optimizer waits on
    # the separate reduce-scatter work before calculating the global clip norm.
    buffer = bucket.buffer()
    future = torch.futures.Future(devices=[buffer.device])
    future.set_result(buffer)
    return future
