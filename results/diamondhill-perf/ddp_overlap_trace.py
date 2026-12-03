"""Summarize an ROCTx-marked FineWeb update from rocprofv3 CSV traces."""

import argparse
import csv
import json
from collections import Counter
from pathlib import Path


def read_csv(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def interval(row):
    return int(row["Start_Timestamp"]), int(row["End_Timestamp"])


def union(intervals):
    merged = []
    for start, end in sorted(intervals):
        if merged and start <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], end))
        else:
            merged.append((start, end))
    return merged


def duration(intervals):
    return sum(end - start for start, end in intervals)


def intersect_duration(left, right):
    return sum(max(0, min(end, other_end) - max(start, other_start))
               for start, end in left for other_start, other_end in right)


def analyze_steps(kernel_path):
    stem = kernel_path.name.removesuffix("_kernel_trace.csv")
    markers = read_csv(kernel_path.with_name(f"{stem}_marker_api_trace.csv"))
    steps = [row for row in markers if row["Function"].split(":", 1)[0] == "training_step"]
    if not steps:
        return
    kernels = read_csv(kernel_path)
    host = read_csv(kernel_path.with_name(f"{stem}_hip_api_trace.csv"))
    collectives = read_csv(kernel_path.with_name(f"{stem}_rccl_api_trace.csv"))
    for step in steps:
        begin, end = interval(step)

        def during(rows):
            return [row for row in rows if begin <= interval(row)[0] < end]

        yield analyze_update(int(stem), step, during(kernels), during(host), during(markers), during(collectives))


def analyze_update(process, step, kernels, host, markers, collectives):

    def dispatched_in(marker):
        begin, end = interval(marker)
        ids = {row["Correlation_Id"] for row in host if begin <= int(row["Start_Timestamp"]) <= end}
        return [row for row in kernels if row["Correlation_Id"] in ids]

    def is_collective(row):
        name = row["Kernel_Name"].lower()
        return name.startswith(("nccl", "rccl"))

    backward = [r for r in markers if r["Function"] == "backward"]
    clip = next(r for r in markers if r["Function"] == "grad_clip")
    clip_start = min(interval(row)[0] for row in dispatched_in(clip))
    backward_compute = [row for row in dispatched_in(backward[-1]) if not is_collective(row)]
    last_grad_end = max(interval(row)[1] for row in backward_compute)
    # ATen implements the default DDP division by a scalar as multiplication
    # by its reciprocal. Other FP32 scalar multiplies may use the same kernel.
    scalar_multiply = "AUnaryFunctor<float, float, float, at::native::binary_internal::MulFunctor<float>"
    scalings = [interval(row) for row in backward_compute
                if "vectorized_elementwise_kernel" in row["Kernel_Name"]
                and scalar_multiply in row["Kernel_Name"]]
    communication = union(interval(row) for row in kernels
                          if is_collective(row) and interval(row)[0] < clip_start)
    compute = union(interval(row) for row in kernels
                    if not is_collective(row) and interval(row)[0] < last_grad_end)
    overlapped = intersect_duration(communication, compute)
    rccl_ns = duration(communication)
    if not rccl_ns:
        raise ValueError("The training region contains no communication kernels before gradient clipping")
    def is_tensor_norm(row):
        name = row["Kernel_Name"]
        return "LpNormFunctor" in name or "lpnorm_cleanup" in name

    tensor_norms = union(map(interval, filter(is_tensor_norm, kernels)))
    norm_ns = duration(tensor_norms)
    norm_before_clip_ns = sum(max(0, min(end, clip_start) - start) for start, end in tensor_norms)
    result = {
        "process": process,
        "agent": kernels[0]["Agent_Id"],
        "step_ms": duration([interval(step)]) / 1e6,
        "backward_microbatches": len(backward),
        "last_backward_compute_ms": duration(union(map(interval, backward_compute))) / 1e6,
        "last_backward_fp32_scalar_multiply_kernels": len(scalings),
        "last_backward_fp32_scalar_multiply_ms": duration(scalings) / 1e6,
        "collective_calls": dict(Counter(row["Function"] for row in collectives
                                        if row["Function"] != "ncclCommGetAsyncError")),
        "gradient_communication_ms": rccl_ns / 1e6,
        "compute_overlap_ms": overlapped / 1e6,
        "overlap_fraction": overlapped / rccl_ns,
        "last_gradient_to_collective_end_ms": max(0, communication[-1][1] - last_grad_end) / 1e6,
        "last_gradient_to_clip_ms": (clip_start - last_grad_end) / 1e6,
        "post_clip_collectives_ms": duration(union(interval(row) for row in kernels
                                                   if is_collective(row) and interval(row)[0] >= clip_start)) / 1e6,
        "clip_tensor_norm_gpu_ms": norm_ns / 1e6,
        "clip_tensor_norm_before_clip_ms": norm_before_clip_ns / 1e6,
        "clip_tensor_norm_with_communication_ms": intersect_duration(tensor_norms, communication) / 1e6,
    }
    if ":" in step["Function"]:
        result.update(step=int(step["Function"].split(":", 1)[1]), step_start_ns=interval(step)[0],
                      step_end_ns=interval(step)[1])
        phases = []
        for marker in markers:
            if marker["Function"] not in ("forward", "backward"):
                continue
            compute_windows = union(interval(row) for row in dispatched_in(marker) if not is_collective(row))
            phases.append({"kind": marker["Function"], "host_start_ns": interval(marker)[0],
                           "host_end_ns": interval(marker)[1], "gpu_start_ns": compute_windows[0][0],
                           "gpu_end_ns": compute_windows[-1][1], "gpu_busy_ms": duration(compute_windows) / 1e6})
        result["microbatch_phases"] = phases
    # With a tied embedding, backward ends by adding the input embedding gradient.
    # Exclude copies inserted after the communication future, which report as
    # backward kernels but already depend on the collective being measured.
    embedding_scatter = [interval(row)[1] for row in backward_compute
                         if "sum_and_scatter<float, long>" in row["Kernel_Name"]]
    if embedding_scatter:
        end = max(embedding_scatter)
        embedding_adds = [interval(row)[1] for row in backward_compute
                          if interval(row)[0] >= end and "CUDAFunctor_add<float>" in row["Kernel_Name"]]
        if embedding_adds:
            end = max(embedding_adds)
            compute_intervals = map(interval, (row for row in kernels
                                               if not is_collective(row) and not is_tensor_norm(row)))
            through_embedding_add = union((start, min(finish, end)) for start, finish in compute_intervals
                                          if start < end)
            result.update(embedding_gradient_add_end_ns=end,
                          embedding_gradient_add_to_collective_end_ms=(communication[-1][1] - end) / 1e6,
                          compute_to_embedding_add_ms=duration(through_embedding_add) / 1e6,
                          clip_tensor_norm_with_gradient_compute_ms=(
                              intersect_duration(tensor_norms, through_embedding_add) / 1e6))
    optimizer = next((r for r in markers if r["Function"] == "optimizer_step"), None)
    if optimizer is not None:
        updates = dispatched_in(optimizer)
        adam = union(interval(row) for row in updates
                     if "FusedOptimizerTensorListMetadata" in row["Kernel_Name"])
        # rocprofv3 reports one RCCL generic kernel name for several operations.
        # The benchmark only issues parameter all-gathers inside this marker.
        gathers = union(interval(row) for row in updates if is_collective(row))
        copies = [interval(row) for row in updates if "at::native::Copy<float, float>" in row["Kernel_Name"]]
        copy_windows = union(copies)
        result.update(
            last_gradient_end_ns=last_grad_end,
            last_gradient_collective_end_ns=communication[-1][1],
            adam_gpu_ms=duration(adam) / 1e6,
            parameter_gather_gpu_ms=duration(gathers) / 1e6,
            gather_overlapped_with_adam_ms=intersect_duration(gathers, adam) / 1e6,
            parameter_copy_kernels=len(copies),
            parameter_copy_gpu_ms=duration(copy_windows) / 1e6,
            parameter_copy_overlap_ms=intersect_duration(copy_windows, union(adam + gathers)) / 1e6,
            optimizer_gpu_span_ms=(max(interval(row)[1] for row in updates)
                                   - min(interval(row)[0] for row in updates)) / 1e6,
        )
    return result


def analyze(kernel_path):
    result, = analyze_steps(kernel_path)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    paths = sorted(args.directory.rglob("*_kernel_trace.csv"))
    rows = []
    for path in paths:
        markers = path.with_name(path.name.replace("_kernel_trace.csv", "_marker_api_trace.csv"))
        if markers.exists():
            rows.extend(analyze_steps(path))
    if not rows:
        parser.error("No ROCTx-marked updates found")
    output = json.dumps(rows, indent=2) + "\n"
    if args.out:
        args.out.write_text(output)
    print(output, end="")


if __name__ == "__main__":
    main()
