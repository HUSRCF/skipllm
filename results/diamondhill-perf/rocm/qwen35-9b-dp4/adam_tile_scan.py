"""Screen AdamW transfer sizes with the shapes of an actual DP4 checkpoint."""

import argparse
import importlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time


DEVICES = (0, 1, 2, 3)
CONFIGURATIONS = [(64, 2), (16, 2), (32, 2), (48, 2), (96, 2), (128, 2), (32, 3), (64, 3)]


def verify_batch_copy(device, generator, stock, candidate):
    import torch

    weights = [torch.nn.Parameter(torch.randn(size, device=device, generator=generator).bfloat16())
               for size in (37, 583901)]
    replicas = [torch.nn.Parameter(weight.detach().clone()) for weight in weights]
    options = dict(lr=1.5e-5, betas=(0.9, 0.95), pinned_state=True, resident_gib=0.0000002, tile_mib=1)
    reference = stock(weights, **options)
    batched = candidate(replicas, **options)
    for step in range(5):
        for index, (weight, replica) in enumerate(zip(weights, replicas, strict=True)):
            gradient = torch.randn(weight.shape, device=device, generator=generator).bfloat16()
            weight.grad = replica.grad = gradient if index or step % 2 == 0 else None
        reference.step()
        batched.step()
        for weight, replica in zip(weights, replicas, strict=True):
            if not torch.equal(weight, replica):
                raise RuntimeError(f"Batched copy changed weights at step {step + 1}")
            for name, value in reference.state[weight].items():
                if not torch.equal(value, batched.state[replica][name]):
                    raise RuntimeError(f"Batched copy changed {name} at step {step + 1}")
    if batched.batch_copy_calls == 0:
        raise RuntimeError("The batched copy fixture did not call HIP")
    return batched.batch_copy_calls


def worker(checkpoint, out, fresh_streams, copy_backend):
    import torch
    import torch.distributed as dist

    from qwen_tiled_adamw import PipelinedTiledGPUAdamW

    rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(rank)
    torch.set_num_threads(1)
    device = torch.device("cuda", rank)
    dist.init_process_group("gloo")
    saved = torch.load(checkpoint / f"rank-{rank}.pt", mmap=True, map_location="meta", weights_only=True)
    saved = saved["optimizer"]
    groups = []
    generator = torch.Generator(device=device).manual_seed(1241 + rank)
    optimizer_class = PipelinedTiledGPUAdamW
    parity_calls = None
    if copy_backend:
        from adam_batch_copy import BatchedCopyAdamW, DirectCopyAdamW

        optimizer_class = BatchedCopyAdamW if copy_backend == "batch" else DirectCopyAdamW
        parity_calls = verify_batch_copy(device, generator, PipelinedTiledGPUAdamW, optimizer_class)
    for group in saved["param_groups"]:
        parameters = []
        for index in group["params"]:
            shape = saved["state"][index]["master"].shape
            parameter = torch.nn.Parameter(torch.empty(shape, device=device, dtype=torch.bfloat16))
            with torch.no_grad():
                parameter.normal_(std=0.025, generator=generator)
            parameter.grad = torch.empty_like(parameter)
            parameter.grad.normal_(std=0.001, generator=generator)
            parameters.append(parameter)
        groups.append(dict(params=parameters, weight_decay=group["weight_decay"]))

    optimizer = optimizer_class(groups, lr=1.5e-5, betas=(0.9, 0.95), pinned_state=True)
    optimizer.step()
    resident = optimizer.resident_bytes - optimizer.bytes_left
    report = dict(rank=rank, resident_bytes=resident, fresh_streams=fresh_streams,
                  copy_backend=copy_backend, batch_copy_fixture_calls=parity_calls, trials=[])
    shuffled = CONFIGURATIONS[1:]
    schedules = [[CONFIGURATIONS[0], *sequence, CONFIGURATIONS[0]] for sequence in (shuffled, shuffled[::-1])]
    if copy_backend:
        schedules = [[(64, 2)] * 4] * 2
    for sweep, sequence in enumerate(schedules):
        for index, (tile_mib, slots) in enumerate(sequence):
            optimizer.tile = (tile_mib << 20) // 4
            optimizer.staging_slots = slots
            if fresh_streams:
                optimizer.scratch = None
                del optimizer.grad
            else:
                # Keep HIP's DMA stream assignment fixed across the size sweep.
                optimizer.grad = torch.empty(optimizer.tile, device=device, dtype=torch.float32)
                optimizer.scratch = [[torch.empty_like(optimizer.grad) for _ in optimizer.state_names]
                                     for _ in range(slots)]
            use_batch_copy = copy_backend is not None and (index + sweep) % 2 == 1
            if copy_backend:
                optimizer.use_batch_copy = use_batch_copy
                calls_before = optimizer.batch_copy_calls
            optimizer.step()
            torch.cuda.reset_peak_memory_stats(device)
            seconds = []
            for _ in range(3):
                dist.barrier()
                start = time.perf_counter()
                optimizer.step()
                seconds.append(time.perf_counter() - start)
            calls = optimizer.batch_copy_calls - calls_before if copy_backend else 0
            if use_batch_copy and calls == 0:
                raise RuntimeError("The timed arm did not call the selected HIP copy API")
            report["trials"].append(dict(sweep=sweep, index=index, tile_mib=tile_mib, slots=slots,
                                         batch_copy=use_batch_copy, batch_copy_calls=calls, seconds=seconds,
                                         peak_allocated=torch.cuda.max_memory_allocated(device)))
            (out / f"rank-{rank}.json").write_text(json.dumps(report, indent=2) + "\n")
            if rank == 0:
                print(f"Sweep {sweep + 1}, {tile_mib} MiB × {slots}, "
                      f"copy API={copy_backend if use_batch_copy else 'torch'}: {seconds}",
                      flush=True)
    dist.destroy_process_group()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--worker", action="store_true")
    parser.add_argument("--fresh-streams", action="store_true", help="Recreate the transfer streams in every trial")
    parser.add_argument("--copy-backend", choices=("batch", "direct"), help="Compare a HIP copy API at a fixed tile size")
    args = parser.parse_args()
    if args.worker:
        worker(args.checkpoint, args.out, args.fresh_streams, args.copy_backend)
        return
    args.out.mkdir()
    env = dict(os.environ, ROCR_VISIBLE_DEVICES="0,1,2,3", OMP_NUM_THREADS="1")
    env.pop("CUDA_VISIBLE_DEVICES", None)
    env.pop("HIP_VISIBLE_DEVICES", None)
    command = [sys.executable, "-m", "torch.distributed.run", "--standalone", "--nproc-per-node=4",
               str(Path(__file__).resolve()), "--worker", *sys.argv[1:]]
    with importlib.import_module("run-diamondhill").lease_group(DEVICES):
        subprocess.run(command, env=env, check=True)


if __name__ == "__main__":
    main()
