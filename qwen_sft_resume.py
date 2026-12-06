"""Rotate sharded SFT recovery state through a shared, serialized staging area."""

import fcntl
import hashlib
import json
import os
import random
import shutil
import tempfile
from contextlib import contextmanager
from pathlib import Path

import torch
import torch.distributed as dist

from teacher_rollouts import digest


def sync_directory(path):
    fd = os.open(path, os.O_DIRECTORY | os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def atomic_save(path, payload):
    with tempfile.NamedTemporaryFile(dir=path.parent, prefix=f".{path.name}-", delete=False) as stream:
        temporary = Path(stream.name)
        try:
            torch.save(payload, stream)
            stream.flush()
            os.fsync(stream.fileno())
            temporary.replace(path)
            sync_directory(path.parent)
        finally:
            temporary.unlink(missing_ok=True)


def write_manifest(path, payload):
    with tempfile.NamedTemporaryFile(dir=path.parent, prefix=f".{path.name}-", mode="w", delete=False) as stream:
        temporary = Path(stream.name)
        try:
            json.dump(payload, stream, allow_nan=False, indent=2)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
            temporary.replace(path)
            sync_directory(path.parent)
        finally:
            temporary.unlink(missing_ok=True)


@contextmanager
def checkpoint_io():
    with Path("/tmp/ckpt_io.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        yield


def checked_copy(source, target):
    sha = hashlib.sha256()
    with source.open("rb") as reader, target.open("wb") as writer:
        while chunk := reader.read(16 * 1024 * 1024):
            sha.update(chunk)
            writer.write(chunk)
        writer.flush()
        os.fsync(writer.fileno())
    expected = sha.hexdigest()
    if target.stat().st_size != source.stat().st_size or digest(target) != expected:
        raise IOError(f"Bad readback for recovery state {target}")
    return expected


class SFTRecovery:
    def __init__(self, out, signature, rank, world, device):
        self.out = out.resolve()
        self.root = self.out / "resume"
        self.pointer = self.root / "latest.json"
        self.signature = signature
        self.rank = rank
        self.world = world
        self.device = device

    def publish(self, stage, progress):
        name = f"step-{progress['step']:06d}"
        previous = json.loads(self.pointer.read_text())["generation"] if self.pointer.is_file() else None
        target = self.root / name
        incoming = self.root / ".incoming"
        if incoming.is_dir():
            shutil.rmtree(incoming)
        if target.exists():
            if previous == name:
                raise RuntimeError(f"Recovery state already published for {name}")
            shutil.rmtree(target)
        incoming.mkdir()
        inventory = {}
        for source in sorted(stage.glob("*.pt")):
            inventory[source.name] = checked_copy(source, incoming / source.name)
        if len(inventory) != 1 + self.world:
            raise RuntimeError("Incomplete recovery checkpoint")
        sync_directory(incoming)
        incoming.replace(target)
        write_manifest(self.pointer, {"generation": name, "signature": self.signature,
                                      "sha256": inventory, "progress": progress})
        # The pointer is durable before deleting any earlier generation.
        for old in self.root.glob("step-*"):
            if old != target and old.is_dir():
                shutil.rmtree(old)
        sync_directory(self.root)

    def save(self, model, optimizer, mask_rng, progress):
        def write_shards(stage):
            if self.rank == 0:
                atomic_save(stage / "model.pt", model.state_dict())
            for owner in range(self.world):
                if self.rank == owner:
                    atomic_save(stage / f"rank-{owner}.pt", {
                        "optimizer": optimizer.optim.state_dict(),
                        "torch_cpu_rng": torch.get_rng_state(),
                        "torch_device_rng": torch.cuda.get_rng_state(self.device),
                        "mask_rng": mask_rng.bit_generator.state,
                        "python_rng": random.getstate(),
                    })
                dist.barrier()

        shared_path = [None]
        if self.rank == 0:
            self.root.mkdir(exist_ok=True)
            tag = hashlib.sha256(os.fsencode(self.out)).hexdigest()[:20]
            with checkpoint_io():
                shm = Path("/dev/shm") / f"skipllm-checkpoints-{os.getuid()}"
                shm.mkdir(mode=0o700, exist_ok=True)
                for stale in shm.glob(f"{tag}-*"):
                    if stale.is_dir():
                        shutil.rmtree(stale)
                with tempfile.TemporaryDirectory(dir=shm, prefix=f"{tag}-") as directory:
                    shared_path[0] = directory
                    dist.broadcast_object_list(shared_path, src=0, device=self.device)
                    stage = Path(directory)
                    write_shards(stage)
                    self.publish(stage, progress)
        else:
            dist.broadcast_object_list(shared_path, src=0, device=self.device)
            write_shards(Path(shared_path[0]))
        dist.barrier()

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
