"""Compare ROCm releases at the same training GEMM layouts."""

import argparse
import hashlib
import json
from pathlib import Path

import torch
from torch.cuda import tunable

from gemm_probe import time_operator
from vocab_lt_scan import matrices, projection_matrices
from web_vocab_gemm_probe import check_output


def library_paths(expected):
    paths = {}
    maps = Path("/proc/self/maps").read_text().splitlines()
    for stem in ("librocblas", "libhipblaslt"):
        matching = {Path(line.rsplit(maxsplit=1)[-1]) for line in maps if f"/{stem}.so." in line}
        if len(matching) != 1:
            raise RuntimeError(f"Expected one {stem} image, found {sorted(matching)}")
        library = matching.pop().resolve()
        if expected is not None and not library.is_relative_to(expected):
            raise RuntimeError(f"{library} was loaded outside {expected}")
        paths[stem] = dict(path=str(library), sha256=hashlib.sha256(library.read_bytes()).hexdigest())
    return paths


def bench(shape, retune=False):
    def gemm():
        return torch.mm(shape.left, shape.right, out=shape.out)

    if retune:
        tunable.tuning_enable(True)
        try:
            gemm()
        finally:
            tunable.tuning_enable(False)
    elapsed = time_operator(gemm)
    uncertainty = check_output(shape.out, shape.left, shape.right)
    rows = torch.linspace(0, shape.out.size(0) - 1, 41, device=shape.out.device).long()
    columns = torch.linspace(0, shape.out.size(1) - 1, 41, device=shape.out.device).long()
    sample = shape.out[rows[:, None], columns].view(torch.int16).cpu().numpy()
    return dict(direction=shape.name, key=shape.signature()[:2], us=elapsed, fp32_sample_l2=uncertainty,
                output_sample_sha256=hashlib.sha256(sample.tobytes()).hexdigest())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--libraries", type=Path)
    tuning = parser.add_mutually_exclusive_group()
    tuning.add_argument("--base", type=Path)
    tuning.add_argument("--tune-out", type=Path)
    parser.add_argument("--rows", type=int, nargs="+", choices=(32768, 49152), default=(32768, 49152))
    parser.add_argument("--workload", choices=("projection", "vocabulary", "both"), default="both")
    args = parser.parse_args()
    if not torch.version.hip or torch.cuda.device_count() != 1:
        parser.error("Expose a single AMD GCD")
    torch.manual_seed(379)
    torch.set_num_threads(1)
    setup = torch.zeros((128, 128), device="cuda", dtype=torch.bfloat16)
    torch.mm(setup, setup)
    expected = args.libraries.resolve() if args.libraries is not None else None
    libraries = library_paths(expected)
    if args.base is not None:
        tunable.enable(True)
        tunable.tuning_enable(False)
        tunable.set_filename("/dev/null")
        if not tunable.read_file(str(args.base)):
            raise ValueError("The supplied tuning table did not match the loaded library")
    if args.tune_out:
        tunable.enable(True)
        tunable.tuning_enable(False)
        tunable.set_filename(str(args.tune_out))
        tunable.set_max_tuning_duration(1)
        tunable.set_max_tuning_iterations(4)
        tunable.set_rotating_buffer_size(0)
    records = []
    for workload, row_counts, factory in (
        ("projection", args.rows, projection_matrices),
        ("vocabulary", (16384,), matrices),
    ):
        if args.workload not in (workload, "both"):
            continue
        for rows in row_counts:
            for shape in factory(rows):
                record = dict(workload=workload, rows=rows, **bench(shape, retune=args.tune_out is not None))
                records.append(record)
                print(json.dumps(record), flush=True)
                result = dict(torch=str(torch.__version__), hip=torch.version.hip,
                              tuned=args.base is not None or args.tune_out is not None,
                              retuned=args.tune_out is not None, libraries=libraries, operators=records)
                args.out.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
