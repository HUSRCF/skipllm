"""Compare DDP transport and bucket choices through the FineWeb training entry point."""

import argparse
import ctypes
import os
import sys
from collections import deque
from contextlib import contextmanager, nullcontext
from pathlib import Path

import torch
import torch.distributed as dist

import native_reader_web_train as trainer
from native_reader_training_bench import tensor_fingerprint


def sample(tensors):
    return torch.cat([tensor.detach().reshape(-1)[::32749]
                      for tensor in tensors if tensor is not None]).float().cpu().tolist()


def deferred_hook(state, bucket: dist.GradBucket) -> torch.futures.Future[torch.Tensor]:
    """Run the same FP32 bucket reductions after the last bucket becomes ready."""
    buffer = bucket.buffer()
    pending = torch.futures.Future(devices=[buffer.device])
    state.append((buffer, pending))
    if bucket.is_last():
        world = dist.get_world_size()
        for gradient, result in state:
            gradient.div_(world)
            work = dist.all_reduce(gradient, async_op=True)

            def finish(future, destination=result):
                try:
                    reduced = future.value()[0]
                except Exception as error:
                    destination.set_exception(error)
                else:
                    destination.set_result(reduced)

            work.get_future().then(finish)
        state.clear()
    return pending


def average_in_collective_hook(
    state, bucket: dist.GradBucket
) -> torch.futures.Future[torch.Tensor]:
    """Keep normal bucket overlap and move the averaging into RCCL."""
    work = dist.all_reduce(bucket.buffer(), op=dist.ReduceOp.AVG, async_op=True)
    return work.get_future().then(lambda future: future.value()[0])


def rank_ordered_average_hook(state, bucket: dist.GradBucket) -> torch.futures.Future[torch.Tensor]:
    """Gather the FP32 contributions in rank order before reducing locally."""
    buffer = bucket.buffer()
    if buffer.dtype != torch.float32:
        raise ValueError("The rank-ordered reduction requires FP32 gradients")
    world = dist.get_world_size()
    buffer.div_(world)
    contributions = buffer.new_empty(world * buffer.numel())

    def reduce_locally(future):
        gathered = future.value()[0].view(world, -1)
        torch.sum(gathered, dim=0, out=buffer)
        return buffer

    work = dist.all_gather_into_tensor(contributions, buffer, async_op=True)
    return work.get_future().then(reduce_locally)


def local_bucket_hook(state, bucket: dist.GradBucket) -> torch.futures.Future[torch.Tensor]:
    """Skip gradient communication in the replicated-input timing fixture."""
    buffer = bucket.buffer()
    future = torch.futures.Future(devices=[buffer.device])
    future.set_result(buffer)
    return future


def alternate_overlap_hook(state, bucket: dist.GradBucket) -> torch.futures.Future[torch.Tensor]:
    """Use early/late/late/early reductions with the same FP32 math in each step."""
    if state["updates"] % 4 in (0, 3):
        buffer = bucket.buffer()
        buffer.div_(dist.get_world_size())
        future = dist.all_reduce(buffer, async_op=True).get_future().then(lambda result: result.value()[0])
    else:
        future = deferred_hook(state["pending"], bucket)
    if bucket.is_last():
        state["updates"] += 1
    return future


def delayed_bucket_hook(state, bucket: dist.GradBucket) -> torch.futures.Future[torch.Tensor]:
    """Compare bucket launch schedules without changing their arithmetic or order."""
    buffer = bucket.buffer()
    future = torch.futures.Future(devices=[buffer.device])
    pending = state["pending"]
    pending.append((buffer, future))
    delay = 0 if bucket.is_last() else state["delays"][state["updates"] % len(state["delays"])]
    while len(pending) > delay:
        gradient, destination = pending.popleft()
        gradient.div_(state["world"])

        def finish(result, output=destination):
            try:
                output.set_result(result.value()[0])
            except Exception as error:
                output.set_exception(error)

        dist.all_reduce(gradient, async_op=True).get_future().then(finish)
    if bucket.is_last():
        state["updates"] += 1
    return future


def split_large_reduction_hook(
    limit_mib: int, bucket: dist.GradBucket
) -> torch.futures.Future[torch.Tensor]:
    """Split large FP32 gradient buckets without copying or changing the DDP schedule."""
    buffer = bucket.buffer()
    buffer.div_(dist.get_world_size())
    limit = limit_mib * 2**20 // buffer.element_size()
    if buffer.numel() <= limit:
        work = dist.all_reduce(buffer, async_op=True)
        return work.get_future().then(lambda future: future.value()[0])
    pieces = buffer.chunk((buffer.numel() + limit - 1) // limit)
    pending = [dist.all_reduce(piece, async_op=True).get_future() for piece in pieces]

    def finish(future):
        for result in future.value():
            result.wait()
        return buffer

    return torch.futures.collect_all(pending).then(finish)


def large_bucket_collective_hook(
    state, bucket: dist.GradBucket
) -> torch.futures.Future[torch.Tensor]:
    """Replace only the oversized tied-embedding bucket on the default RCCL stream."""
    buffer = bucket.buffer()
    world = dist.get_world_size()
    buffer.div_(world)
    if buffer.numel() * buffer.element_size() < 128 * 2**20:
        work = dist.all_reduce(buffer, async_op=True)
    elif state["mode"] == "reduce-broadcast":
        # Both phases enqueue on the same process group, in the same order on every rank.
        state["calls"] += 1
        dist.reduce(buffer, dst=0, async_op=True)
        work = dist.broadcast(buffer, src=0, async_op=True)
    else:
        if buffer.numel() % world:
            raise ValueError("The oversized bucket must divide evenly among ranks")
        state["calls"] += 1
        shard = buffer.new_empty(buffer.numel() // world)
        dist.reduce_scatter_tensor(shard, buffer, async_op=True)
        work = dist.all_gather_into_tensor(buffer, shard, async_op=True)
    return work.get_future().then(lambda future: future.value()[0])


class BucketNormOverlap:
    """Measure each tensor's L2 norm once its FP32 DDP bucket has been reduced."""

    def __init__(self):
        self.norms = {}

    @torch.no_grad()
    def clip(self, parameters, max_norm):
        parameters = list(parameters)
        gradients = [parameter for parameter in parameters if parameter.grad is not None]
        # Match clip_grad_norm_ by combining per-tensor norms in model order.
        total = torch.linalg.vector_norm(torch.stack([self.norms[p] for p in gradients]), 2)
        self.norms.clear()
        torch.nn.utils.clip_grads_with_norm_(parameters, max_norm, total)
        return total


def bucket_norm_overlap_hook(
    state, bucket: dist.GradBucket
) -> torch.futures.Future[torch.Tensor]:
    gradients = bucket.gradients()
    parameters = bucket.parameters()
    buffer = bucket.buffer()
    if buffer.dtype != torch.float32:
        raise ValueError("Bucket norm overlap expects FP32 DDP gradients")
    buffer.div_(dist.get_world_size())

    def reduced(future):
        reduced_buffer = future.value()[0]
        # The DDP hook future records completion after this callback's GPU work.
        with torch.no_grad():
            norms = torch._foreach_norm(gradients, 2)
        state.norms.update(zip(parameters, norms))
        return reduced_buffer

    return dist.all_reduce(buffer, async_op=True).get_future().then(reduced)


def main():
    parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    buckets = parser.add_mutually_exclusive_group()
    buckets.add_argument("--probe-bucket-mib", type=int)
    buckets.add_argument("--probe-bucket-caps-mib", type=int, nargs="+")
    transport = parser.add_mutually_exclusive_group()
    transport.add_argument("--probe-bf16", action="store_true")
    transport.add_argument("--probe-hierarchical", action="store_true")
    transport.add_argument("--probe-deferred-reduction", action="store_true")
    transport.add_argument("--probe-alternate-overlap", action="store_true")
    transport.add_argument("--probe-schedule-delays", nargs="+", type=int)
    transport.add_argument("--probe-average-in-collective", action="store_true")
    transport.add_argument("--probe-rank-ordered-average", action="store_true")
    transport.add_argument("--probe-split-large-reduction-mib", type=int)
    transport.add_argument("--probe-large-bucket-collective", choices=("reduce-broadcast", "scatter-gather"))
    transport.add_argument("--probe-overlap-clip-norm", action="store_true")
    transport.add_argument("--probe-local-buckets", action="store_true")
    transport.add_argument("--probe-sharded-adam",
                           choices=("serial", "overlap", "overlap-direct", "abba", "overlap-direct-abba"))
    parser.add_argument("--probe-priority-stream", action="store_true")
    parser.add_argument("--probe-batched-grad-copy", action="store_true")
    parser.add_argument("--probe-reuse-grad-views", action="store_true")
    parser.add_argument("--probe-all-parameters-used", action="store_true")
    parser.add_argument("--probe-cpu-init", action="store_true")
    parser.add_argument("--probe-bypass-single-rank-ddp", action="store_true")
    parser.add_argument("--probe-overlap-metrics", action="store_true")
    parser.add_argument("--probe-replicated-input", action="store_true")
    parser.add_argument("--deep-only-steps", type=int, default=200)
    parser.add_argument("--probe-audit", type=Path, required=True)
    parser.add_argument("--probe-audit-step", type=int, default=2)
    parser.add_argument("--probe-rank-map", type=Path)
    profiler = parser.add_mutually_exclusive_group()
    profiler.add_argument("--probe-roctx", action="store_true")
    profiler.add_argument("--probe-cuda-trace", type=Path)
    parser.add_argument("--probe-trace-step", type=int, default=8)
    parser.add_argument("--probe-trace-steps", type=int, nargs="+")
    probe, arguments = parser.parse_known_args()
    trace_steps = set(probe.probe_trace_steps or [probe.probe_trace_step])
    capacities = probe.probe_bucket_caps_mib or [probe.probe_bucket_mib or 25]
    if ("--benchmark" not in arguments or min(probe.probe_audit_step, probe.probe_trace_step, *capacities) <= 0
            or (probe.probe_split_large_reduction_mib is not None
                and probe.probe_split_large_reduction_mib <= 0)
            or probe.probe_bucket_mib == 0):
        parser.error("The DDP probe requires benchmark mode and positive steps and bucket capacities")
    if probe.probe_trace_steps and (not probe.probe_roctx or min(trace_steps) <= 0):
        parser.error("Tracing multiple positive updates requires ROCTx")
    if (probe.probe_roctx or probe.probe_cuda_trace) and probe.probe_audit_step in trace_steps:
        parser.error("Trace a different update from the state audit")
    if probe.probe_schedule_delays is not None and min(probe.probe_schedule_delays) < 0:
        parser.error("Bucket delays must be non-negative")
    if probe.probe_cuda_trace and (torch.version.hip or os.environ.get("WORLD_SIZE") != "1"):
        parser.error("The CUDA trace requires one NVIDIA rank")
    if probe.probe_all_parameters_used and "--dynamic" in arguments and probe.deep_only_steps != 0:
        parser.error("The all-parameters-used probe requires dual-path training from the first update")
    if probe.probe_reuse_grad_views and (
        probe.probe_sharded_adam or ("--dynamic" in arguments and probe.deep_only_steps != 0)
    ):
        parser.error("Gradient view reuse requires every parameter to be used at every update")
    if probe.probe_overlap_clip_norm and probe.probe_bypass_single_rank_ddp:
        parser.error("Overlapping the clip norm requires DDP buckets")
    if probe.probe_local_buckets and not probe.probe_replicated_input:
        parser.error("Disabling gradient communication is only valid for the replicated-input fixture")
    if probe.probe_sharded_adam and ("--dynamic" not in arguments or probe.deep_only_steps != 0
                                    or "--resume-from" in arguments or probe.probe_all_parameters_used
                                    or probe.probe_bypass_single_rank_ddp):
        parser.error("Sharded Adam requires fresh dual-path state and stable DDP buckets")

    original_ddp = trainer.DistributedDataParallel
    large_bucket = {"mode": probe.probe_large_bucket_collective, "calls": 0}
    bucket_norms = BucketNormOverlap() if probe.probe_overlap_clip_norm else None
    if bucket_norms is not None:
        torch.nn.utils.clip_grad_norm_ = bucket_norms.clip
    if probe.probe_replicated_input:
        original_rows = trainer.PackedRows.rows

        def replicated_rows(data, first, count):
            return original_rows(data, first - dist.get_rank() * count, count)

        trainer.PackedRows.rows = replicated_rows
    if probe.probe_priority_stream:
        original_init_group = dist.init_process_group

        def init_priority_group(*args, **kwargs):
            options = dist.ProcessGroupNCCL.Options()
            options.is_high_priority_stream = True
            return original_init_group(*args, pg_options=options, **kwargs)

        dist.init_process_group = init_priority_group
    sharded = None
    if probe.probe_sharded_adam:
        from sharded_adam_probe import ShardedUpdate, scatter_hook

        sharded = ShardedUpdate(probe.probe_sharded_adam)
    if probe.probe_cpu_init:
        original_init = trainer.WebReader.init_weights

        def initialize_on_cpu(model):
            device = next(model.parameters()).device
            with torch.random.fork_rng(devices=[]):
                torch.random.default_generator.manual_seed(torch.initial_seed())
                original_init(model.cpu())
            model.to(device)

        trainer.WebReader.init_weights = initialize_on_cpu
    tracing = False

    def trace_range(name):
        return nullcontext()

    if sharded is not None:
        torch.nn.utils.clip_grad_norm_ = sharded.clip
    if probe.probe_roctx:
        roctx = ctypes.CDLL("librocprofiler-sdk-roctx.so.1")
        roctx.roctxProfilerResume.argtypes = [ctypes.c_uint64]
        roctx.roctxProfilerPause.argtypes = [ctypes.c_uint64]
        roctx.roctxRangePushA.argtypes = [ctypes.c_char_p]
        original_backward = torch.autograd.backward
        original_clip = torch.nn.utils.clip_grad_norm_
        original_forward = trainer.WebReader.forward

        @contextmanager
        def trace_range(name):
            if tracing:
                roctx.roctxRangePushA(name)
            try:
                yield
            finally:
                if tracing:
                    roctx.roctxRangePop()

        def trace_backward(*args, **kwargs):
            with trace_range(b"backward"):
                return original_backward(*args, **kwargs)

        def trace_clip(*args, **kwargs):
            with trace_range(b"grad_clip"):
                return original_clip(*args, **kwargs)

        torch.autograd.backward = trace_backward
        torch.nn.utils.clip_grad_norm_ = trace_clip
        if probe.probe_trace_steps:
            def trace_forward(model, *args, **kwargs):
                with trace_range(b"forward"):
                    return original_forward(model, *args, **kwargs)

            trainer.WebReader.forward = trace_forward

    def wrap_ddp(*args, **kwargs):
        if probe.probe_rank_map is not None:
            rank = dist.get_rank()
            properties = torch.cuda.get_device_properties(torch.cuda.current_device())
            trainer.write_json(probe.probe_rank_map / f"rank-{rank}.json", {
                "rank": rank, "pid": os.getpid(), "cpu_affinity": sorted(os.sched_getaffinity(0)),
                "uuid": str(properties.uuid), "rocr_visible_devices": os.environ.get("ROCR_VISIBLE_DEVICES"),
            })
        if probe.probe_bypass_single_rank_ddp:
            if dist.get_world_size() != 1:
                raise ValueError("The DDP bypass is limited to a single rank")
            model = args[0]
            model.no_sync = nullcontext
            return model
        if probe.probe_bucket_mib is not None:
            kwargs["bucket_cap_mb"] = probe.probe_bucket_mib
        if probe.probe_bucket_caps_mib is not None:
            kwargs["bucket_cap_mb_list"] = probe.probe_bucket_caps_mib
        if probe.probe_batched_grad_copy:
            kwargs["batched_grad_copy"] = True
        if probe.probe_all_parameters_used:
            kwargs["find_unused_parameters"] = False
        parallel = original_ddp(*args, **kwargs)
        if probe.probe_bf16:
            from torch.distributed.algorithms.ddp_comm_hooks.default_hooks import bf16_compress_hook

            parallel.register_comm_hook(None, bf16_compress_hook)
        if probe.probe_hierarchical:
            from topology_reduce_probe import PackageReduction, hierarchical_hook

            state = PackageReduction(torch.cuda.current_device())
            parallel.register_comm_hook(state, hierarchical_hook)
        if probe.probe_deferred_reduction:
            parallel.register_comm_hook([], deferred_hook)
        if probe.probe_alternate_overlap:
            parallel.register_comm_hook({"pending": [], "updates": 0}, alternate_overlap_hook)
        if probe.probe_schedule_delays is not None:
            parallel.register_comm_hook(dict(pending=deque(), delays=probe.probe_schedule_delays,
                                             updates=0, world=dist.get_world_size()), delayed_bucket_hook)
        if probe.probe_average_in_collective:
            parallel.register_comm_hook(None, average_in_collective_hook)
        if probe.probe_rank_ordered_average:
            parallel.register_comm_hook(None, rank_ordered_average_hook)
        if probe.probe_split_large_reduction_mib is not None:
            parallel.register_comm_hook(probe.probe_split_large_reduction_mib, split_large_reduction_hook)
        if probe.probe_large_bucket_collective:
            parallel.register_comm_hook(large_bucket, large_bucket_collective_hook)
        if bucket_norms is not None:
            parallel.register_comm_hook(bucket_norms, bucket_norm_overlap_hook)
        if probe.probe_local_buckets:
            parallel.register_comm_hook(None, local_bucket_hook)
        if sharded is not None:
            parallel.register_comm_hook(sharded, scatter_hook)
        return parallel

    cuda_profile = None

    def finish_cuda_trace():
        nonlocal cuda_profile
        if cuda_profile is not None:
            cuda_profile.stop()
            cuda_profile.export_chrome_trace(str(probe.probe_cuda_trace))
            cuda_profile = None

    class AuditedAdamW(torch.optim.AdamW):
        updates = 0

        def zero_grad(self, set_to_none=True):
            nonlocal tracing, cuda_profile
            if probe.probe_roctx:
                if tracing:
                    roctx.roctxRangePop()
                    roctx.roctxProfilerPause(0)
                current_step = self.updates + 1
                tracing = current_step in trace_steps
                if tracing:
                    roctx.roctxProfilerResume(0)
                    label = f"training_step:{current_step}".encode() if probe.probe_trace_steps else b"training_step"
                    roctx.roctxRangePushA(label)
            if probe.probe_cuda_trace:
                finish_cuda_trace()
                if self.updates + 1 == probe.probe_trace_step:
                    cuda_profile = torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CUDA])
                    cuda_profile.start()
            return super().zero_grad(set_to_none=set_to_none and not probe.probe_reuse_grad_views)

        def step(self, closure=None):
            self.updates += 1

            def update():
                with trace_range(b"optimizer_step"):
                    if sharded is not None:
                        return sharded.step(self)
                    return super(AuditedAdamW, self).step(closure)

            if self.updates != probe.probe_audit_step:
                return update()
            if probe.probe_large_bucket_collective and large_bucket["calls"] != self.updates:
                raise RuntimeError("Expected one oversized gradient reduction per update")
            params = [parameter for group in self.param_groups for parameter in group["params"]]
            gradients = (sharded.gather_gradients(params) if sharded is not None
                         else [parameter.grad for parameter in params])
            record = {"gradient_sha256": tensor_fingerprint(gradients),
                      "before_sha256": tensor_fingerprint(params)}
            gradient_sample = sample(gradients)
            result = update()
            record["after_sha256"] = tensor_fingerprint(params)
            moments = sharded.gather_moments(params) if sharded is not None else self.state
            record["moment_sha256"] = tensor_fingerprint(
                moments[p][key] for p in params if moments[p]
                for key in ("exp_avg", "exp_avg_sq")
            )
            peers = [None] * dist.get_world_size()
            dist.all_gather_object(peers, record)
            if any(peer != record for peer in peers):
                raise RuntimeError("The reduced gradient, updated parameters or moments differ among ranks")
            if dist.get_rank() == 0:
                trainer.write_json(probe.probe_audit, dict(
                    **record, gradient_sample=gradient_sample, parameter_sample=sample(params),
                    world=dist.get_world_size(), step=self.updates,
                    bucket_mib=probe.probe_bucket_mib, bucket_caps_mib=probe.probe_bucket_caps_mib,
                    bf16=probe.probe_bf16, batched_grad_copy=probe.probe_batched_grad_copy,
                    hierarchical=probe.probe_hierarchical,
                    deferred_reduction=probe.probe_deferred_reduction,
                    alternate_overlap=probe.probe_alternate_overlap,
                    schedule_delays=probe.probe_schedule_delays,
                    average_in_collective=probe.probe_average_in_collective,
                    rank_ordered_average=probe.probe_rank_ordered_average,
                    split_large_reduction_mib=probe.probe_split_large_reduction_mib,
                    large_bucket_collective=probe.probe_large_bucket_collective,
                    large_bucket_calls=large_bucket["calls"],
                    reuse_grad_views=probe.probe_reuse_grad_views,
                    sharded_adam=probe.probe_sharded_adam,
                    direct_weight_gathers=sharded.direct_gathers if sharded is not None else None,
                    overlap_metrics=probe.probe_overlap_metrics,
                    overlap_clip_norm=probe.probe_overlap_clip_norm,
                    replicated_input=probe.probe_replicated_input,
                    local_buckets=probe.probe_local_buckets,
                    priority_stream=probe.probe_priority_stream,
                    all_parameters_used=probe.probe_all_parameters_used,
                    cpu_init=probe.probe_cpu_init,
                    bypass_single_rank_ddp=probe.probe_bypass_single_rank_ddp,
                ))
            return result

    trainer.DistributedDataParallel = wrap_ddp
    torch.optim.AdamW = AuditedAdamW
    if probe.probe_overlap_metrics:
        original_run = trainer.run

        def run_with_overlapped_metrics(args):
            return original_run(args, overlap_metrics=True)

        trainer.run = run_with_overlapped_metrics
    sys.argv = [sys.argv[0], *arguments, "--deep-only-steps", str(probe.deep_only_steps)]
    trainer.main()
    finish_cuda_trace()


if __name__ == "__main__":
    main()
