"""Screen same-layout BF16 FFN weight GEMMs under the training stream dependency."""

import argparse
from contextlib import ExitStack, contextmanager
import ctypes as ct
from dataclasses import replace
import json
from pathlib import Path

import torch
from torch.cuda import tunable

from ffn_gradient_orientation_probe import kernels
from gemm_probe import time_operator
from native_reader_wave64_swiglu import backward as swiglu_backward


class Library:
    def __init__(self, path):
        self.library = ct.CDLL(str(path.resolve()))
        self.prepare = self.library.prepare_vocab_gemm
        self.prepare.argtypes = [ct.c_int] * 8 + [ct.c_void_p] * 4 + [ct.c_uint64, ct.c_int, ct.c_int32]
        self.prepare.restype = ct.c_void_p
        self.launch = self.library.run_prepared_vocab_gemm
        self.launch.argtypes = [ct.c_void_p, ct.c_void_p]
        self.launch.restype = ct.c_int
        self.destroy = self.library.destroy_prepared_vocab_gemm
        self.destroy.argtypes = [ct.c_void_p]
        self.destroy.restype = None
        self.workspace = torch.empty(256 * 2**20, device="cuda", dtype=torch.uint8)

    @contextmanager
    def plan(self, shape, config):
        index, target = config
        handle = self.prepare(*shape.signature()[2], shape.right.data_ptr(), shape.left.data_ptr(),
                              shape.out.data_ptr(), self.workspace.data_ptr(), self.workspace.numel(), index, target)

        def run():
            status = self.launch(handle, torch.cuda.current_stream().cuda_stream)
            if status:
                raise RuntimeError(f"hipBLASLt launch status {status} for {config}")

        try:
            yield run if handle else None
        finally:
            if handle:
                torch.cuda.synchronize()
                self.destroy(handle)


@contextmanager
def output_partition_plan(library, shape, config):
    tile, algorithm = config
    portions = [replace(shape, left=left, out=out) for left, out in
                zip(shape.left.split(tile), shape.out.split(tile), strict=True)]
    with ExitStack() as stack:
        if algorithm is None:
            def run():
                for part in portions:
                    torch.mm(part.left, part.right, out=part.out)
            yield run
        else:
            plans = [stack.enter_context(library.plan(part, (algorithm, 0))) for part in portions]

            def run():
                for launch in plans:
                    launch()
            yield run if all(plans) else None


def measure(shape, rows, indices, incumbent, library, reverse, *, split_output=False):
    outputs, width = shape.out.shape
    gradient = shape.left.T
    weight = shape.out.new_empty((outputs, width)).normal_(std=.02)
    dx_output = shape.right.new_empty(shape.right.shape)
    packed = shape.out.new_empty((rows, 4096)).normal_() if shape.name == "down" else None
    initial = torch.randn(shape.out.shape, device="cuda", dtype=torch.float32)
    destination = torch.empty_like(initial)
    main = torch.cuda.current_stream()
    side = torch.cuda.Stream()

    def reference():
        torch.mm(shape.left, shape.right, out=shape.out)

    def chain():
        torch.mm(gradient, weight, out=dx_output)
        if packed is not None:
            swiglu_backward(packed, dx_output)
        else:
            torch.nn.functional.rms_norm(dx_output, (width,))

    def accumulate(run):
        run()
        destination.add_(shape.out)

    def pair(run):
        side.wait_stream(main)
        chain()
        with torch.cuda.stream(side):
            accumulate(run)
        main.wait_stream(side)

    def timings(run):
        destination.copy_(initial)
        return dict(isolated_us=time_operator(run), paired_us=time_operator(lambda: pair(run)))

    def readback(run):
        destination.copy_(initial)
        pair(run)
        return shape.out.clone(), destination.clone()

    def count_errors(actual, expected):
        return [int((x.view(dtype) != y.view(dtype)).count_nonzero())
                for x, y, dtype in zip(actual, expected, (torch.int16, torch.int32), strict=True)]

    baseline = timings(reference)
    expected = readback(reference)
    if split_output:
        configs = [(outputs // count, index) for count in (2, 4, 8)
                   for index in dict.fromkeys([None, *incumbent, *indices[:8]])]
        open_plan = lambda config: output_partition_plan(library, shape, config)
    else:
        configs = [(index, 0) for index in dict.fromkeys([*incumbent, *indices])]
        configs += [(index, target) for index in dict.fromkeys([*incumbent, *indices[:8]]) for target in (40, 64, 88)]
        open_plan = lambda config: library.plan(shape, config)
    results = []
    for config in reversed(configs) if reverse else configs:
        with open_plan(config) as run:
            if run is None:
                results.append(dict(config=config, supported=False))
                continue
            actual = readback(run)
            results.append(dict(config=config, supported=True, mismatches=count_errors(actual, expected), **timings(run)))

    finalists = sorted((row for row in results if row.get("mismatches") == [0, 0]), key=lambda row: row["paired_us"])
    checks = []
    for candidate in finalists[:4]:
        config = candidate["config"]
        with open_plan(config) as run:
            checks.append(dict(config=config, timings=[timings(reference), timings(run), timings(run), timings(reference)],
                               mismatches=count_errors(readback(run), expected)))

    # Replay all finalists after changing both operands, including a polarised
    # gradient with alternating signs and small per-channel perturbations.
    shape.right.normal_(std=.02)
    gradient.normal_(std=.01)
    gradient[::2].mul_(-3)
    second_expected = readback(reference)
    for row in checks:
        with open_plan(row["config"]) as run:
            row["second_input_mismatches"] = count_errors(readback(run), second_expected)
    return dict(rows=rows, projection=shape.name, split_output=split_output, key=shape.signature()[:2],
                baseline=[baseline, timings(reference)],
                chain_us=time_operator(chain), sweep=results, checks=checks)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rows", type=int, choices=(32768, 49152), required=True)
    parser.add_argument("--table", type=Path, required=True)
    parser.add_argument("--algorithms", type=Path, required=True)
    parser.add_argument("--library", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--reverse", action="store_true")
    parser.add_argument("--split-output", nargs="?", const="gate-up", choices=("gate-up", "down"),
                        help="Tile one projection's output with the full K dimension")
    args = parser.parse_args()
    if not torch.version.hip or torch.cuda.device_count() != 1:
        parser.error("Expose one ROCm GCD")
    torch.manual_seed(379)
    torch.set_num_threads(1)
    tunable.set_filename("/dev/null")
    tunable.enable(True)
    tunable.tuning_enable(False)
    if not tunable.read_file(str(args.table)):
        raise RuntimeError("Could not load the training tuning table")
    directions = {row["direction"]: row for row in json.loads(args.algorithms.read_text())}
    library = Library(args.library)
    result = []
    with torch.no_grad():
        shapes = kernels(args.rows, "dw")
        for shape in shapes:
            if args.split_output and shape.name != args.split_output:
                continue
            entry = directions[f"{shape.name}-dw"]
            ranked = sorted(entry["screen"], key=lambda row: row["us"])
            indices = list(dict.fromkeys(row["index"] for row in ranked))
            solutions = [337] if shape.name == "gate-up" else [1461]
            result.append(measure(shape, args.rows, indices, solutions, library, args.reverse,
                                  split_output=bool(args.split_output)))
            args.out.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
            print(shape.name, "finished", len(result[-1]["checks"]), flush=True)


if __name__ == "__main__":
    main()
