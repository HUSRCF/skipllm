"""Exercise the production recovery writer on two confined Gloo CPU ranks."""

from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
import copy
from pathlib import Path
import random
import tempfile
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

import qwen_sft_resume as recovery


def tensor_equal(actual, expected):
    if torch.is_tensor(expected):
        assert torch.equal(actual, expected)
    elif isinstance(expected, dict):
        assert actual.keys() == expected.keys()
        for name, value in expected.items():
            tensor_equal(actual[name], value)
    elif isinstance(expected, (tuple, list)):
        assert len(expected) == len(actual)
        for value, other in zip(actual, expected, strict=True):
            tensor_equal(value, other)
    else:
        assert actual == expected


def worker(rank, root):
    torch.set_num_threads(1)
    dist.init_process_group("gloo", init_method=f"file://{root / 'rendezvous'}", rank=rank, world_size=2)
    torch.manual_seed(577)
    model = torch.nn.Linear(512, 768)
    torch.manual_seed(881 + rank)
    random.seed(320 + rank)
    optimizer = SimpleNamespace(optim=torch.optim.AdamW(model.parameters()))
    for parameter in model.parameters():
        parameter.grad = torch.randn_like(parameter)
    optimizer.optim.step()
    # Save one shared model and different shards, as in a sharded optimizer.
    for parameter in model.parameters():
        dist.broadcast(parameter.detach(), src=0)
    mask = np.random.default_rng(113 + rank)
    device_rng = torch.Generator().manual_seed(422 + rank).get_state()
    simulated_rng = [device_rng.clone()]
    save = recovery.SFTRecovery(root / "output", "cpu-overlap-probe", rank, 2, torch.device("cpu"))
    expected_model = copy.deepcopy(model.state_dict())
    expected_optimizer = copy.deepcopy(optimizer.optim.state_dict())
    verify = recovery.verify_recovery_file

    def corrupt(path, record):
        if rank == 1 and path.name == "rank-1.pt":
            with path.open("r+b") as stream:
                stream.seek(record["bytes"] // 2)
                byte = stream.read(1)[0]
                stream.seek(-1, 1)
                stream.write(bytes([byte ^ 1]))
        return verify(path, record)

    def get_rng(*_):
        return simulated_rng[0]

    def set_rng(value, *_):
        simulated_rng[0] = value

    try:
        with (patch.object(torch.cuda, "get_rng_state", get_rng),
              patch.object(torch.cuda, "set_rng_state", set_rng),
              patch.object(recovery, "checkpoint_io", nullcontext)):
            save.save(model, optimizer, mask, {"step": 1})
            committed = save.pointer.read_bytes()
            with patch.object(recovery, "verify_recovery_file", corrupt):
                try:
                    save.save(model, optimizer, mask, {"step": 2})
                except RuntimeError as error:
                    assert "Bad readback for recovery state" in str(error)
                else:
                    raise AssertionError("The corrupted generation was published")
            assert save.pointer.read_bytes() == committed
            assert (save.root / "step-000001").is_dir()
            rng_state = torch.get_rng_state()
            python_state = random.getstate()
            mask_state = copy.deepcopy(mask.bit_generator.state)
            save.save(model, optimizer, mask, {"step": 2})
            assert not (save.root / "step-000001").exists()
            assert not (save.root / ".incoming").exists()
            with torch.no_grad():
                for parameter in model.parameters():
                    parameter.zero_()
            optimizer.optim.state.clear()
            torch.manual_seed(0)
            random.seed(0)
            mask.random()
            simulated_rng[0] = torch.zeros_like(device_rng)
            assert save.restore(model, optimizer, mask) == {"step": 2}
            tensor_equal(model.state_dict(), expected_model)
            tensor_equal(optimizer.optim.state_dict(), expected_optimizer)
            assert torch.equal(torch.get_rng_state(), rng_state)
            assert torch.equal(simulated_rng[0], device_rng)
            assert mask.bit_generator.state == mask_state and random.getstate() == python_state
        print(f"rank {rank}: corruption rejected, retry published, model/optimizer/RNG restored", flush=True)
    finally:
        dist.destroy_process_group()


class ShortStream:
    def write(self, data):
        return len(data) - 1


def main():
    with ThreadPoolExecutor(max_workers=1) as pool:
        writer = recovery.CheckpointWriter(ShortStream(), pool)
        try:
            writer.write(bytes(2 * 1024**2))
        except OSError as error:
            assert "Short write" in str(error)
        else:
            raise AssertionError("Short write went undetected")
        assert writer.nbytes == 0
    with tempfile.TemporaryDirectory(prefix="skipllm-gloo-recovery-", dir="/dev/shm") as path:
        root = Path(path)
        (root / "output").mkdir()
        mp.spawn(worker, args=(root,), nprocs=2, join=True)


if __name__ == "__main__":
    main()
