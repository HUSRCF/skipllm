"""Bound the compute units available to the asynchronous FFN weight-gradient stream."""

import argparse
import ctypes as ct
import json
from pathlib import Path
from statistics import median

import torch
from torch.cuda import tunable

from ffn_deferred_weight_probe import Replay, WeightGradientQueue, bitwise_equal, time_updates
from native_reader_gpu_availability import check_timing_gpu


class HIPStreamMasks:
    def __init__(self, device):
        self.device = device
        torch.cuda.set_device(device)
        # Use the same HIP runtime already loaded by ROCm PyTorch.
        libraries = {line.split()[-1] for line in Path("/proc/self/maps").read_text().splitlines()
                     if "/libamdhip64.so" in line}
        if len(libraries) != 1:
            raise RuntimeError("Expected a single loaded HIP runtime")
        library = ct.CDLL(libraries.pop())
        self.create = library.hipExtStreamCreateWithCUMask
        self.read = library.hipExtStreamGetCUMask
        self.destroy = library.hipStreamDestroy
        self.create.argtypes = ct.POINTER(ct.c_void_p), ct.c_uint32, ct.POINTER(ct.c_uint32)
        self.read.argtypes = ct.c_void_p, ct.c_uint32, ct.POINTER(ct.c_uint32)
        self.destroy.argtypes = (ct.c_void_p,)
        for function in (self.create, self.read, self.destroy):
            function.restype = ct.c_int
        # gfx90a exposes up to 128 CU positions per GCD.
        self.words = ct.c_uint32 * 4
        self.default = self.mask(torch.cuda.Stream(device=device).cuda_stream)
        self.positions = [32 * i + bit for i, word in enumerate(self.default)
                          for bit in range(32) if word & (1 << bit)]

    @staticmethod
    def check(status, operation):
        if status:
            raise RuntimeError(f"{operation} returned HIP status {status}")

    def mask(self, pointer):
        mask = self.words()
        self.check(self.read(pointer, len(mask), mask), "hipExtStreamGetCUMask")
        return list(mask)

    def limit(self, count):
        if not 0 < count <= len(self.positions):
            raise ValueError(f"Cannot choose {count} positions from {len(self.positions)}")
        words = self.words()
        for index in range(count):
            position = self.positions[index * len(self.positions) // count]
            words[position // 32] |= 1 << (position % 32)
        pointer = ct.c_void_p()
        self.check(self.create(ct.byref(pointer), len(words), words), "hipExtStreamCreateWithCUMask")
        try:
            actual = self.mask(pointer)
            if actual != list(words):
                raise RuntimeError(f"HIP selected CU mask {actual}, requested {list(words)}")
            return torch.cuda.ExternalStream(pointer.value, device=self.device), actual
        except BaseException:
            self.destroy(pointer)
            raise


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--tuning-table", type=Path, required=True)
    parser.add_argument("--rows", type=int, choices=(32768, 49152), default=49152)
    parser.add_argument("--cu-counts", nargs="+", type=int, default=(16, 24, 32, 48, 64, 80))
    parser.add_argument("--reverse", action="store_true")
    args = parser.parse_args()
    if not torch.version.hip or torch.cuda.device_count() != 1 or torch.cuda.get_device_properties(0).gcnArchName.split(":")[0] != "gfx90a":
        parser.error("Expose one gfx90a GCD")
    check_timing_gpu()
    tunable.enable(True)
    tunable.tuning_enable(False)
    tunable.set_filename("/dev/null")
    if not tunable.read_file(str(args.tuning_table)):
        raise ValueError("Could not load the production GEMM tuning table")
    torch.manual_seed(379)
    tail = 32768 if args.rows == 49152 else 49152
    replay = Replay((args.rows, tail), 4)
    reference = replay.gradients_and_adam()
    device = torch.device("cuda", 0)
    masks = HIPStreamMasks(device)
    default = WeightGradientQueue(device, 1)
    reserved_streams = []
    variants = []
    counts = tuple(dict.fromkeys(args.cu_counts))
    for count in reversed(counts) if args.reverse else counts:
        stream, mask = masks.limit(count)
        # Keep streams alive until process exit because the caching allocator records their handles.
        reserved_streams.append(stream)
        queue = WeightGradientQueue(device, 1, stream=stream)
        measured = replay.gradients_and_adam(queue)
        exact = {key: all(bitwise_equal(a, b) for a, b in zip(reference[key], measured[key], strict=True))
                 for key in reference}
        del measured
        if not all(exact.values()):
            raise RuntimeError(f"The CU mask changed FFN numerical results: {exact}")
        before = time_updates(lambda: replay.update(default), 6)
        candidate = time_updates(lambda: replay.update(queue), 8)
        after = time_updates(lambda: replay.update(default), 6)
        variants.append(dict(requested_positions=count, mask=mask, exact=exact, before=before,
                             after=after, candidate=candidate,
                             speedup=median((before["median_ms"], after["median_ms"])) / candidate["median_ms"]))
    check_timing_gpu()
    report = dict(device=torch.cuda.get_device_name(), torch=str(torch.__version__), hip=torch.version.hip, rows=replay.lengths,
                  default_mask=masks.default, compute_units=torch.cuda.get_device_properties(0).multi_processor_count,
                  variant_order=[row["requested_positions"] for row in variants], variants=variants)
    args.out.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
