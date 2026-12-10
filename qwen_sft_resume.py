"""Rotate sharded SFT recovery state on shared storage."""

import errno
import fcntl
import hashlib
import json
import os
import random
import shutil
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager, nullcontext
from functools import wraps
from pathlib import Path

import torch
import torch.distributed as dist

from teacher_rollouts import digest


CHECKPOINT_RETRY_DELAYS = (3, 10, 30)


def retry_checkpoint_io(operation):
    @wraps(operation)
    def run(path, *args, **kwargs):
        for delay in (*CHECKPOINT_RETRY_DELAYS, None):
            try:
                return operation(path, *args, **kwargs)
            except (OSError, RuntimeError) as error:
                io_error = error
                if isinstance(error, RuntimeError):
                    # The PyTorch zip finalizer can mask a stream write error.
                    io_error = error.__cause__ or error.__context__
                if (delay is None or not isinstance(io_error, OSError)
                        or io_error.errno not in (errno.EIO, errno.ETIMEDOUT)):
                    raise
                print(f"[checkpoint] {operation.__name__} {path}: {io_error}. Retrying in {delay}s.", flush=True)
                time.sleep(delay)

    return run


def _sync_directory(path):
    fd = os.open(path, os.O_DIRECTORY | os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


sync_directory = retry_checkpoint_io(_sync_directory)


@retry_checkpoint_io
def atomic_save(path, payload):
    with tempfile.NamedTemporaryFile(dir=path.parent, prefix=f".{path.name}-", delete=False) as stream:
        temporary = Path(stream.name)
        try:
            torch.save(payload, stream)
            stream.flush()
            os.fsync(stream.fileno())
            temporary.replace(path)
            _sync_directory(path.parent)
        finally:
            temporary.unlink(missing_ok=True)


@retry_checkpoint_io
def write_manifest(path, payload):
    with tempfile.NamedTemporaryFile(dir=path.parent, prefix=f".{path.name}-", mode="w", delete=False) as stream:
        temporary = Path(stream.name)
        try:
            json.dump(payload, stream, allow_nan=False, indent=2)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
            temporary.replace(path)
            _sync_directory(path.parent)
        finally:
            temporary.unlink(missing_ok=True)


@contextmanager
def checkpoint_io():
    with Path("/tmp/ckpt_io.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        yield


class CheckpointWriter:
    def __init__(self, stream, executor=None):
        self.stream = stream
        self.executor = executor
        self.sha = hashlib.sha256()
        self.nbytes = 0

    def write(self, chunk):
        data = memoryview(chunk)
        digest = None
        if self.executor is not None and data.nbytes >= 1024**2:
            digest = self.executor.submit(self.sha.update, data)
        try:
            count = self.stream.write(data)
            if count != data.nbytes:
                raise OSError(errno.EIO, "Short write while serializing recovery state")
        finally:
            # Torch lends the storage buffer only for the duration of this callback.
            if digest is not None:
                digest.result()
        if digest is None:
            self.sha.update(data)
        self.nbytes += count
        return count

    def flush(self):
        self.stream.flush()


@retry_checkpoint_io
def write_recovery_file(path, payload):
    start = time.monotonic()
    # Each attempt serializes the same live state to a fresh inode. A failed
    # attempt never becomes one of the checkpoint generation's named shards.
    with tempfile.TemporaryDirectory(dir=path.parent, prefix=".retry-shard-") as directory:
        candidate = Path(directory) / path.name
        with candidate.open("xb") as stream, ThreadPoolExecutor(max_workers=1) as executor:
            writer = CheckpointWriter(stream, executor)
            torch.save(payload, writer)
            writer.flush()
            os.fsync(stream.fileno())
        candidate.replace(path)
    return {"bytes": writer.nbytes, "sha256": writer.sha.hexdigest(), "write_seconds": time.monotonic() - start}


@retry_checkpoint_io
def verify_recovery_file(path, record):
    start = time.monotonic()
    if path.stat().st_size != record["bytes"] or digest(path) != record["sha256"]:
        raise OSError(errno.EIO, "Bad readback for recovery state", path)
    return time.monotonic() - start


class SFTRecovery:
    def __init__(self, out, signature, rank, world, device):
        self.out = out.resolve()
        self.root = self.out / "resume"
        self.pointer = self.root / "latest.json"
        self.signature = signature
        self.rank = rank
        self.world = world
        self.device = device

    def prepare_generation(self, name):
        self.root.mkdir(exist_ok=True)
        previous = json.loads(self.pointer.read_text())["generation"] if self.pointer.is_file() else None
        target = self.root / name
        incoming = self.root / ".incoming"
        if target.exists() and previous == name:
            raise RuntimeError(f"Recovery state already published for {name}")
        if incoming.is_dir():
            shutil.rmtree(incoming)
        if target.exists():
            shutil.rmtree(target)
        incoming.mkdir()

    def publish(self, name, inventory, progress):
        incoming = self.root / ".incoming"
        target = self.root / name
        expected = {"model.pt", *(f"rank-{rank}.pt" for rank in range(self.world))}
        if inventory.keys() != expected or {p.name for p in incoming.iterdir()} != expected:
            raise RuntimeError("Incomplete recovery checkpoint")
        sync_directory(incoming)
        incoming.replace(target)
        sync_directory(self.root)
        write_manifest(self.pointer, {"generation": name, "signature": self.signature,
                                      "sha256": inventory, "progress": progress})
        # The pointer is durable before deleting any earlier generation.
        for old in self.root.glob("step-*"):
            if old != target and old.is_dir():
                shutil.rmtree(old)
        sync_directory(self.root)

    def owner_action(self, owner, action):
        result = [None, None]
        if self.rank == owner:
            try:
                result[0] = action()
            except Exception as exc:
                result[1] = f"{type(exc).__name__}: {exc}"
        dist.broadcast_object_list(result, src=owner, device=self.device)
        if result[1] is not None:
            raise RuntimeError(f"Recovery operation on rank {owner} failed: {result[1]}")
        return result[0]

    def save(self, model, optimizer, mask_rng, progress):
        name = f"step-{progress['step']:06d}"
        incoming = self.root / ".incoming"
        shard_name = f"rank-{self.rank}.pt"
        local_names = ("model.pt", shard_name) if self.rank == 0 else (shard_name,)

        def write_shard():
            records = {}
            if self.rank == 0:
                records["model.pt"] = write_recovery_file(incoming / "model.pt", model.state_dict())
            records[shard_name] = write_recovery_file(incoming / shard_name, {
                "optimizer": optimizer.optim.state_dict(),
                "torch_cpu_rng": torch.get_rng_state(),
                "torch_device_rng": torch.cuda.get_rng_state(self.device),
                "mask_rng": mask_rng.bit_generator.state,
                "python_rng": random.getstate(),
            })
            return records

        start = time.monotonic()
        with checkpoint_io() if self.rank == 0 else nullcontext():
            self.owner_action(0, lambda: self.prepare_generation(name))
            write_start = time.monotonic()
            records = {}
            for owner in range(self.world):
                records.update(self.owner_action(owner, write_shard))
            read_start = time.monotonic()
            try:
                readback = {file: verify_recovery_file(incoming / file, records[file]) for file in local_names}
                local_result = (readback, None)
            except Exception as exc:
                local_result = ({}, f"rank {self.rank}: {type(exc).__name__}: {exc}")
            results = [None] * self.world
            dist.all_gather_object(results, local_result)
            if failures := [error for _, error in results if error is not None]:
                raise RuntimeError("Recovery readback failed: " + ", ".join(failures))
            publish_start = time.monotonic()
            inventory = {file: record["sha256"] for file, record in records.items()}
            self.owner_action(0, lambda: self.publish(name, inventory, progress))
            if self.rank == 0:
                for reports, _ in results:
                    for file, elapsed in reports.items():
                        records[file]["readback_seconds"] = elapsed
                print(json.dumps({"checkpoint_step": progress["step"], "checkpoint_save_seconds": time.monotonic() - start,
                                  "serialize_seconds": read_start - write_start,
                                  "readback_seconds": publish_start - read_start,
                                  "publish_seconds": time.monotonic() - publish_start,
                                  "files": records}), flush=True)

    def restore(self, model, optimizer, mask_rng):
        if not self.pointer.is_file():
            return None
        manifest = json.loads(self.pointer.read_text())
        if manifest["signature"] != self.signature:
            raise ValueError("Recovery checkpoint belongs to a different training configuration")
        target = self.root / manifest["generation"]
        shard = f"rank-{self.rank}.pt"
        names = ("model.pt", shard) if self.rank == 0 else (shard,)
        for name in names:
            if digest(target / name) != manifest["sha256"][name]:
                raise IOError(f"Bad recovery SHA256 for {target / name}")
        dist.barrier()
        weights = torch.load(target / "model.pt", mmap=True, map_location="cpu", weights_only=True)
        model.load_state_dict(weights, strict=True)
        del weights
        state = torch.load(target / shard, mmap=True, map_location="cpu", weights_only=True)
        optimizer.optim.load_state_dict(state["optimizer"])
        torch.set_rng_state(state["torch_cpu_rng"])
        torch.cuda.set_rng_state(state["torch_device_rng"], self.device)
        mask_rng.bit_generator.state = state["mask_rng"]
        random.setstate(state["python_rng"])
        dist.barrier()
        return manifest["progress"]
