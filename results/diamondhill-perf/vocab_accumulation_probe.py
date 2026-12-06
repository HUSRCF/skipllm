"""Compare exact BF16-to-FP32 accumulation for one full vocabulary weight gradient."""

import argparse
import json
from pathlib import Path

import torch
import triton
from triton import language as tl

from gemm_probe import time_operator


@triton.jit
def accumulate(accumulator, gradient, count: tl.constexpr, block: tl.constexpr,
               load_cache: tl.constexpr = "", store_cache: tl.constexpr = ""):
    offsets = tl.program_id(0) * block + tl.arange(0, block)
    valid = offsets < count
    current = tl.load(accumulator + offsets, valid, other=0, cache_modifier=load_cache)
    incoming = tl.load(gradient + offsets, valid, other=0, cache_modifier=load_cache).to(tl.float32)
    tl.store(accumulator + offsets, current + incoming, valid, cache_modifier=store_cache)


def accumulate_with_config(destination, gradient, config):
    count = destination.numel()
    block, waves, load_cache, store_cache = config
    accumulate[(triton.cdiv(count, block),)](
        destination, gradient, count, block, load_cache, store_cache, num_warps=waves
    )


def training_shapes(shapes):
    configs = [
        (block, waves, load, store)
        for block, waves in ((512, 2), (1024, 2), (2048, 2), (2048, 4), (4096, 4),
                             (8192, 4), (8192, 8), (16384, 8))
        for load, store in (("", ""), (".cg", ".cs"), ("", ".cs"))
    ]
    report = {}
    for name, count in shapes.items():
        start = torch.randn(count, dtype=torch.float32, device="cuda") * 0.001
        inputs = [torch.randn(count, dtype=torch.bfloat16, device="cuda") * 2.0 ** -scale
                  for scale in (4, 8, 12)]
        # Include signed zero, nearly cancelling operands, and large finite values.
        inputs[0][:8] = inputs[0].new_tensor([-0., 0., 1., -1., 2.0**-40, -2.0**-40, 2.0**32, -2.0**32])
        start[:8] = start.new_tensor([-0., -0., -1., 1., -2.0**-40, 2.0**-40, -2.0**32, 2.0**32])
        output = torch.empty_like(start)

        def sequence(implementation):
            output.copy_(start)
            for incoming in inputs:
                implementation(incoming)
            return output.view(torch.int32).clone()

        # Rotate over three buffers so the BF16 reads and FP32 writes do not just time one hot region.
        rotate = [torch.empty_like(start) for _ in inputs]
        for destination in rotate:
            destination.copy_(start)

        def timed(implementation):
            return time_operator(lambda: [implementation(dst, src) for dst, src in zip(rotate, inputs, strict=True)]) / len(inputs)

        reference = sequence(output.add_)
        before = timed(torch.Tensor.add_)
        candidates = []
        for config in configs:
            try:
                actual = sequence(lambda src: accumulate_with_config(output, src, config))
                mismatch = int(torch.count_nonzero(actual != reference))
                elapsed = timed(lambda dst, src: accumulate_with_config(dst, src, config))
                candidates.append(dict(config=config, mismatches=mismatch, us=elapsed))
            except (RuntimeError, ValueError, triton.OutOfResources) as error:
                candidates.append(dict(config=config, error=str(error)))
        after = timed(torch.Tensor.add_)
        exact = [r for r in candidates if r.get("mismatches") == 0]
        report[name] = dict(elements=count, baseline_us=[before, after],
                            candidates=candidates, fastest=min(exact, key=lambda row: row["us"], default=None))
    return report


def probe(count):
    start = torch.randn(count, dtype=torch.float32, device="cuda") * 0.001
    inputs = [torch.randn(count, dtype=torch.bfloat16, device="cuda") * (2.0 ** -power)
              for power in (4, 8, 12)]
    output = torch.empty_like(start)

    def separate(gradient):
        return output.add_(gradient.float())

    def mixed(gradient):
        return output.add_(gradient)

    def exact_sequence(implementation):
        output.copy_(start)
        for gradient in inputs:
            implementation(gradient)
        return output.clone()

    reference = exact_sequence(separate)
    baseline = time_operator(lambda: separate(inputs[0]))
    candidates = [{"method": "mixed_atten",
                   "mismatches": int(torch.count_nonzero(exact_sequence(mixed).view(torch.int32) !=
                                                         reference.view(torch.int32))),
                   "us": time_operator(lambda: mixed(inputs[0]))}]
    for block, warps in ((512, 2), (1024, 2), (2048, 2), (2048, 4), (4096, 4), (4096, 8), (8192, 4)):
        def trial(gradient):
            return accumulate[(triton.cdiv(count, block),)](output, gradient, count, block, num_warps=warps)

        mismatches = int(torch.count_nonzero(exact_sequence(trial).view(torch.int32) != reference.view(torch.int32)))
        candidates.append(dict(method="triton", block=block, warps=warps, mismatches=mismatches,
                               us=time_operator(lambda: trial(inputs[0]))))
    return dict(elements=count, baseline_us=baseline, candidates=candidates)


def gate_up_with_streams(table, rows):
    from torch.cuda import tunable
    from ffn_gradient_orientation_probe import kernels

    tunable.set_filename("/dev/null")
    tunable.enable(True)
    tunable.tuning_enable(False)
    if not tunable.read_file(str(table)):
        raise RuntimeError(f"Could not load the training tuning table {table}")
    shape, = (shape for shape in kernels(rows, "dw") if shape.name == "gate-up")
    gradient = shape.left.T
    weight = torch.randn_like(shape.out)
    dx = torch.empty_like(shape.right)
    initial = torch.randn_like(shape.out, dtype=torch.float32)
    destination = torch.empty_like(initial)
    main = torch.cuda.current_stream()
    side = torch.cuda.Stream()

    def run(candidate):
        side.wait_stream(main)
        torch.mm(gradient, weight, out=dx)
        with torch.cuda.stream(side):
            torch.mm(shape.left, shape.right, out=shape.out)
            if candidate:
                accumulate_with_config(destination, shape.out, (512, 2, ".cg", ".cs"))
            else:
                destination.add_(shape.out)
        main.wait_stream(side)

    def snapshot(candidate):
        destination.copy_(initial)
        run(candidate)
        return tuple(t.clone() for t in (dx, shape.out, destination))

    ref, actual = snapshot(False), snapshot(True)
    exact = [torch.equal(a.view(bits), b.view(bits)) for a, b, bits in
             zip(ref, actual, (torch.int16, torch.int16, torch.int32), strict=True)]
    timings = [time_operator(lambda: run(candidate)) for candidate in (False, True, True, False)]
    return dict(rows=rows, paired_us=timings, exact=exact)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--training-shapes", choices=("ffn", "vocabulary"))
    parser.add_argument("--overlap-table", type=Path)
    parser.add_argument("--rows", type=int, choices=(32768, 49152))
    args = parser.parse_args()
    if not torch.version.hip or torch.cuda.device_count() != 1:
        parser.error("Select one AMD GCD")
    torch.manual_seed(379)
    if args.overlap_table is not None:
        if args.rows is None or args.training_shapes is not None:
            parser.error("Use --overlap-table with one --rows value and no --training-shapes")
        result = gate_up_with_streams(args.overlap_table, args.rows)
    elif args.training_shapes == "ffn":
        result = training_shapes(dict(gate_up=4096 * 768, down=768 * 2048))
    elif args.training_shapes == "vocabulary":
        result = training_shapes(dict(vocabulary=50257 * 768))
    else:
        result = probe(50257 * 768)
    text = json.dumps(result, indent=2, allow_nan=False) + "\n"
    args.out.write_text(text)
    print(text, end="")


if __name__ == "__main__":
    main()
