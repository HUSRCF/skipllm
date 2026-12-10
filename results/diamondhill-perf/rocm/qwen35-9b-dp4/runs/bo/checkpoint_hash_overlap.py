"""CPU-only comparison of sharded checkpoint writes with an overlapped digest."""

from concurrent.futures import ThreadPoolExecutor
import argparse
import hashlib
from importlib.util import module_from_spec, spec_from_file_location
import json
import os
from pathlib import Path
from statistics import median
import tempfile
import time

import torch

from qwen_sft_resume import CheckpointWriter, verify_recovery_file, write_recovery_file


class OverlappedWriter(CheckpointWriter):
    def __init__(self, stream, pool):
        super().__init__(stream)
        self.pool = pool
        self.large_writes = 0

    def write(self, chunk):
        data = memoryview(chunk)
        if data.nbytes < 1024**2:
            return super().write(data)

        # Torch borrows the storage buffer for the callback. Both readers must finish before returning.
        digest = self.pool.submit(self.sha.update, data)
        try:
            count = self.stream.write(data)
            if count != data.nbytes:
                raise OSError("Short write while serializing recovery state")
        finally:
            digest.result()
        self.large_writes += 1
        self.nbytes += count
        return count


def write_overlapped(path, payload):
    begin = time.monotonic()
    with path.open("xb") as stream, ThreadPoolExecutor(max_workers=1) as pool:
        writer = OverlappedWriter(stream, pool)
        torch.save(payload, writer)
        writer.flush()
        os.fsync(stream.fileno())
    return dict(bytes=writer.nbytes, sha256=writer.sha.hexdigest(), write_seconds=time.monotonic() - begin,
                large_writes=writer.large_writes)


def bench(parent, payload, pairs, baseline, candidate):
    observations = []
    with tempfile.TemporaryDirectory(prefix="skipllm-hash-overlap-", dir=parent) as work:
        root = Path(work)
        names = ("stock", "overlap")
        inventory = set()
        for sequence in range(pairs):
            for arm in (names if sequence % 2 == 0 else names[::-1]):
                path = root / f"{arm}.pt"
                save = baseline if arm == "stock" else candidate
                record = save(path, payload)
                inventory.add((record["bytes"], record["sha256"]))
                record["verify_seconds"] = verify_recovery_file(path, record)
                observations.append(dict(sequence=sequence, arm=arm, **record))
                path.unlink()
        assert len(inventory) == 1, inventory
        path = root / "failure-check.pt"
        record = candidate(path, payload)
        with path.open("r+b") as stream:
            stream.seek(record["bytes"] // 2)
            original = stream.read(1)
            stream.seek(-1, os.SEEK_CUR)
            stream.write(bytes((original[0] ^ 1,)))
        try:
            verify_recovery_file(path, record)
        except OSError:
            pass
        else:
            raise AssertionError("Corrupted checkpoint passed readback")
    return observations


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--parent", type=Path, default=Path("/dev/shm"))
    parser.add_argument("--pairs", type=int, default=6)
    parser.add_argument("--mib-per-tensor", type=int, default=64)
    parser.add_argument("--out", type=Path, default=Path("checkpoint-cpu.json"))
    parser.add_argument("--reference-recovery", type=Path, help="Compare the current writer to this reference module")
    args = parser.parse_args()
    if args.pairs < 1 or args.mib_per_tensor < 1:
        parser.error("The pair count and tensor size must be positive")
    torch.set_num_threads(1)
    torch.manual_seed(814)
    elements = args.mib_per_tensor * 1024**2 // 4
    payload = {f"adamw.{name}": torch.randn(elements) for name in ("master", "exp_avg", "exp_avg_sq", "extra")}
    payload["signature"] = hashlib.sha256(b"skipllm-checkpoint-hash-overlap").hexdigest()
    baseline, candidate = write_recovery_file, write_overlapped
    if args.reference_recovery is not None:
        spec = spec_from_file_location("reference_recovery", args.reference_recovery)
        reference = module_from_spec(spec)
        spec.loader.exec_module(reference)
        baseline, candidate = reference.write_recovery_file, write_recovery_file
    rows = bench(args.parent, payload, args.pairs, baseline, candidate)
    stats = {arm: median(row["write_seconds"] for row in rows if row["arm"] == arm)
             for arm in ("stock", "overlap")}
    result = dict(torch=torch.__version__, location=str(args.parent.resolve()), identical=True, rejected_corruption=True,
                  bytes=rows[0]["bytes"], write_seconds=stats,
                  throughput_ratio=stats["stock"] / stats["overlap"], trials=rows)
    args.out.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({key: value for key, value in result.items() if key != "trials"}, indent=2))


if __name__ == "__main__":
    main()
