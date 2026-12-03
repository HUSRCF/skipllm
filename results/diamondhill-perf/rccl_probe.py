"""Measure and verify RCCL collectives on the selected DiamondHill GCDs."""

import argparse
import json
import os
from datetime import timedelta
from pathlib import Path

import torch
import torch.distributed as dist


def collective(args, count, dtype, device):
    if args.backend == "rccl":
        buffer = torch.empty(count, dtype=dtype, device=device)

        def reduce():
            dist.all_reduce(buffer)
            return buffer

        if args.collective == "reduce-scatter-all-gather":
            world = dist.get_world_size()
            if count % world:
                raise ValueError("Reduce-scatter requires equal-sized shards")
            shard = torch.empty(count // world, dtype=dtype, device=device)

            def reduce():
                dist.reduce_scatter_tensor(shard, buffer)
                dist.all_gather_into_tensor(buffer, shard)
                return buffer

        if args.collective == "broadcast":
            def reduce():
                dist.broadcast(buffer, src=0)
                return buffer
        elif args.collective == "reduce-broadcast":
            def reduce():
                dist.reduce(buffer, dst=0)
                dist.broadcast(buffer, src=0)
                return buffer
    else:
        from torch.distributed import _symmetric_memory as symm

        buffer = symm.empty(count, dtype=dtype, device=device)
        group = dist.group.WORLD
        memory = symm.rendezvous(buffer, group)
        if memory is None:
            raise RuntimeError("Symmetric memory rendezvous returned no peer mapping")
        output = torch.empty_like(buffer)
        op = (torch.ops.symm_mem.one_shot_all_reduce_out if args.backend == "one-shot"
              else torch.ops.symm_mem.two_shot_all_reduce_out)

        def reduce():
            return op(buffer, "sum", group.group_name, output)

    return buffer, reduce


def verify(buffer, reduce, rank, world, broadcast=False):
    positions = torch.arange(buffer.numel(), dtype=torch.int32, device=buffer.device)
    for iteration in range(3):
        positions.add_(19 + iteration)
        pattern = (positions + rank * 7).remainder_(31).sub_(15)
        buffer.copy_(pattern)
        result = reduce()
        expected = sum((positions + peer * 7).remainder_(31).sub_(15)
                       for peer in range(1 if broadcast else world))
        if not (result == expected).all().item():
            raise ValueError(f"Inexact rank-coded sum at repetition {iteration}")
    del positions, pattern, expected

    generator = torch.Generator(device=buffer.device).manual_seed(211 + rank)
    buffer.normal_(mean=0, std=0.125, generator=generator)
    reference = buffer.float().clone()
    if broadcast:
        dist.broadcast(reference, src=0)
    else:
        dist.all_reduce(reference)
    result = reduce().float()
    delta = result - reference
    absolute = delta.abs().max()
    relative_l2 = torch.linalg.vector_norm(delta) / torch.linalg.vector_norm(reference)
    tolerance = 0.007 if buffer.dtype == torch.bfloat16 else 2e-6
    if not torch.isfinite(relative_l2).item() or relative_l2.item() > tolerance:
        raise ValueError(f"Random sum mismatch: relative L2 {float(relative_l2):.6g}")
    return torch.stack((absolute, relative_l2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--backend", choices=("rccl", "one-shot", "two-shot"), default="rccl")
    parser.add_argument("--collective", choices=("all-reduce", "reduce-scatter-all-gather", "broadcast",
                                                "reduce-broadcast"),
                        default="all-reduce")
    parser.add_argument("--symmetric-allocator", choices=("CUDA", "NCCL"))
    parser.add_argument("--dtype", choices=("bfloat16", "float32"), default="bfloat16")
    parser.add_argument("--sizes", type=int, nargs="+", default=(1, 25, 128, 384))
    parser.add_argument("--iterations", type=int, default=40)
    args = parser.parse_args()
    if min(args.iterations, *args.sizes) <= 0:
        parser.error("Use positive payload sizes and iteration count")
    if args.collective != "all-reduce" and args.backend != "rccl":
        parser.error("Alternate collectives require RCCL")
    rank = int(os.environ["LOCAL_RANK"])
    device = torch.device("cuda", rank)
    torch.cuda.set_device(device)
    dist.init_process_group("nccl", device_id=device, timeout=timedelta(seconds=35))
    world = dist.get_world_size()
    dtype = getattr(torch, args.dtype)
    if args.symmetric_allocator:
        from torch.distributed import _symmetric_memory as symm

        symm.set_backend(args.symmetric_allocator)
    report = []
    for mib in args.sizes:
        count = mib * 2**20 // dtype.itemsize
        buffer, reduce = collective(args, count, dtype, device)
        error = verify(buffer, reduce, rank, world, broadcast=args.collective == "broadcast")
        dist.all_reduce(error, op=dist.ReduceOp.MAX)
        buffer.zero_()
        for _ in range(10):
            reduce()
        dist.barrier()
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        for _ in range(args.iterations):
            reduce()
        end.record()
        end.synchronize()
        elapsed = torch.tensor(start.elapsed_time(end) / args.iterations, device=device)
        dist.all_reduce(elapsed, op=dist.ReduceOp.MAX)
        ms = elapsed.item()
        report.append(dict(mib=mib, milliseconds=ms, payload_gb_per_second=mib * 2**20 / (ms * 1e6),
                           max_abs_error=float(error[0]), relative_l2=float(error[1])))
        del buffer, reduce
    if rank == 0:
        data = dict(torch=str(torch.__version__), hip=torch.version.hip, rccl=torch.cuda.nccl.version(),
                    world=world, gpus=os.environ["ROCR_VISIBLE_DEVICES"], backend=args.backend,
                    collective=args.collective, dtype=args.dtype,
                    symmetric_allocator=args.symmetric_allocator,
                    configuration={name: os.environ[name] for name in
                                   ("NCCL_P2P_READ_ENABLE", "NCCL_CUMEM_ENABLE", "NCCL_ALGO", "NCCL_PROTO",
                                    "NCCL_MIN_NCHANNELS", "NCCL_MAX_NCHANNELS")
                                   if name in os.environ},
                    scratch_reclaim=os.environ.get("HSA_NO_SCRATCH_RECLAIM", "default"), rows=report)
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(data, indent=2) + "\n")
        print(json.dumps(data), flush=True)
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
