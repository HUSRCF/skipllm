"""Compare topology-aware FP32 averaging with RCCL on four dual-GCD MI250s."""

import argparse
import json
import os
from datetime import timedelta
from pathlib import Path

import torch
import torch.distributed as dist


class PackageReduction:
    def __init__(self, device):
        world = dist.get_world_size()
        if world != 8:
            raise ValueError("The probe expects four adjacent pairs of GCDs")
        rank = dist.get_rank()
        pairs = [dist.new_group([r, r + 1]) for r in range(0, world, 2)]
        lanes = [dist.new_group(list(range(offset, world, 2))) for offset in range(2)]
        self.package = pairs[rank // 2]
        self.lane = lanes[rank % 2]
        self.stream = torch.cuda.Stream(device=device)
        self.world = world

    def reduce(self, gradient):
        if gradient.dtype != torch.float32 or gradient.ndim != 1:
            raise ValueError("The probe expects a flat FP32 gradient")
        length = gradient.numel()
        origin = torch.cuda.current_stream(gradient.device)
        with torch.cuda.stream(self.stream):
            self.stream.wait_stream(origin)
            gradient.record_stream(self.stream)
            packed = gradient
            if length % 2:
                packed = gradient.new_empty(length + 1)
                packed[:length].copy_(gradient)
                packed[length:].zero_()
            packed.div_(self.world)
            shard = gradient.new_empty(packed.numel() // 2)

            # Each wait orders the next communicator on this stream.
            dist.reduce_scatter_tensor(shard, packed, group=self.package, async_op=True).wait()
            dist.all_reduce(shard, group=self.lane, async_op=True).wait()
            work = dist.all_gather_into_tensor(packed, shard, group=self.package, async_op=True)
        return packed[:length], work


def hierarchical_hook(state, bucket: dist.GradBucket) -> torch.futures.Future[torch.Tensor]:
    result, work = state.reduce(bucket.buffer())

    def finish(future):
        future.value()
        return result

    return work.get_future().then(finish)


def native_reduce(gradient):
    gradient.div_(dist.get_world_size())
    return gradient, dist.all_reduce(gradient, async_op=True)


def verify(buffer, reduction, rank, world):
    pattern = torch.arange(buffer.numel(), dtype=torch.int32, device=buffer.device).remainder_(19)
    for offset in (-9, -3, 1):
        buffer.copy_(pattern + (rank + offset))
        result, work = reduction(buffer)
        work.wait()
        expected = pattern + ((world - 1) / 2 + offset)
        if not torch.equal(result, expected):
            raise ValueError(f"Incorrect exact average for {buffer.numel()} elements")
    del pattern, expected

    generator = torch.Generator(device=buffer.device).manual_seed(211 + rank)
    buffer.normal_(generator=generator)
    reference, work = native_reduce(buffer.clone())
    work.wait()
    result, work = reduction(buffer)
    work.wait()
    delta = result - reference
    relative = torch.linalg.vector_norm(delta) / torch.linalg.vector_norm(reference)
    errors = torch.stack((delta.abs().max(), relative))
    dist.all_reduce(errors, op=dist.ReduceOp.MAX)
    if not torch.isfinite(errors).all().item() or errors[1].item() > 2e-6:
        raise ValueError(f"FP32 average disagrees with RCCL: {errors.tolist()}")
    return errors.tolist()


def measure(buffer, reduction, iterations):
    buffer.zero_()
    for _ in range(8):
        _, work = reduction(buffer)
        work.wait()
    dist.barrier()
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(iterations):
        _, work = reduction(buffer)
        work.wait()
    end.record()
    end.synchronize()
    elapsed = torch.tensor(start.elapsed_time(end) / iterations, device=buffer.device)
    dist.all_reduce(elapsed, op=dist.ReduceOp.MAX)
    return elapsed.item()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--iterations", type=int, default=40)
    args = parser.parse_args()
    local_rank = int(os.environ["LOCAL_RANK"])
    device = torch.device("cuda", local_rank)
    torch.cuda.set_device(device)
    dist.init_process_group("nccl", device_id=device, timeout=timedelta(seconds=40))
    rank = dist.get_rank()
    world = dist.get_world_size()
    hierarchy = PackageReduction(device)
    odd_check = verify(torch.empty(257, dtype=torch.float32, device=device), hierarchy.reduce, rank, world)
    rows = []
    for mib in (1, 25, 128, 384):
        buffer = torch.empty(mib * 2**18, dtype=torch.float32, device=device)
        absolute, relative = verify(buffer, hierarchy.reduce, rank, world)
        rows.append(dict(mib=mib, native_ms=measure(buffer, native_reduce, args.iterations),
                         hierarchical_ms=measure(buffer, hierarchy.reduce, args.iterations),
                         max_abs_error=absolute, relative_l2=relative))
    if rank == 0:
        report = dict(world=world, gpus=os.environ["ROCR_VISIBLE_DEVICES"],
                      torch=str(torch.__version__), hip=torch.version.hip, rccl=torch.cuda.nccl.version(),
                      odd_count_errors=odd_check, rows=rows)
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(report, indent=2) + "\n")
        print(json.dumps(report), flush=True)
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
