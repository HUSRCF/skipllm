"""Audit parameter and checkpoint equivalence across two ZeRO transport modes."""

import hashlib
import json
from pathlib import Path
import random
import sys

import torch


def read_json(path):
    return json.loads(path.read_text())


def metrics(directory):
    return [{k: v for k, v in json.loads(line).items() if k not in {"wall_sec", "memory_gib"}}
            for line in (directory / "curve.jsonl").read_text().splitlines()]


def tensors_equal(first, second):
    if isinstance(first, torch.Tensor) and isinstance(second, torch.Tensor):
        return (first.dtype == second.dtype and first.shape == second.shape
                and torch.equal(first.reshape(-1).view(torch.uint8), second.reshape(-1).view(torch.uint8)))
    if isinstance(first, dict) and isinstance(second, dict):
        return first.keys() == second.keys() and all(tensors_equal(first[k], second[k]) for k in first)
    if isinstance(first, (tuple, list)) and type(first) is type(second):
        return len(first) == len(second) and all(tensors_equal(a, b) for a, b in zip(first, second))
    return first == second


def tensor_digest(tensors):
    sha = hashlib.sha256()
    nbytes = 0
    for name, tensor in sorted(tensors.items()):
        sha.update(json.dumps([name, str(tensor.dtype), list(tensor.shape)]).encode())
        raw = tensor.reshape(-1).view(torch.uint8)
        for chunk in raw.split(32 << 20):
            sha.update(chunk.numpy())
        nbytes += raw.numel()
    return {"sha256": sha.hexdigest(), "tensors": len(tensors), "bytes": nbytes}


def load(path):
    return torch.load(path, map_location="cpu", mmap=True, weights_only=True)


def main():
    torch.set_num_threads(1)
    reference, current = map(Path, sys.argv[1:3])
    stage = sys.argv[3]
    assert stage in ("old-to-new", "new-to-old")
    main_log = Path(stage + ".log").read_text()
    assert "Resuming at step 4/5" in main_log
    assert ("ZeRO parameter sync: all-gather, sharded gradient clipping enabled" in main_log) == (stage == "old-to-new")
    expected, actual = metrics(reference), metrics(current)
    assert [line["step"] for line in actual] == list(range(1, 6))
    assert expected == actual
    assert all(read_json(reference / f"subval-step-{step}.json") ==
               read_json(current / f"subval-step-{step}.json") for step in (0, 5))
    previous_manifest = read_json(reference / "resume/latest.json")
    updated_manifest = read_json(current / "resume/latest.json")
    assert previous_manifest["signature"] == updated_manifest["signature"]
    old_generation = reference / "resume" / previous_manifest["generation"]
    new_generation = current / "resume" / updated_manifest["generation"]
    assert previous_manifest["generation"] == updated_manifest["generation"] == "step-000003"
    final_old = load(reference / "final.pt")
    final_new = load(current / "final.pt")
    assert final_old["step"] == final_new["step"] == 5
    assert final_old["subval"] == final_new["subval"]
    digest = tensor_digest(final_new["model"])
    assert digest == tensor_digest(final_old["model"])
    del final_old, final_new
    report = dict(stage=stage, resumed_update=4, step_metrics_equal=True, heldout_equal=True,
                  final_parameters_equal=True, final_model=digest)
    if stage == "new-to-old":
        design = read_json(Path("new-save.design.json"))
        assert design["zero_parameter_sync"] == "all-gather" and design["zero_sharded_clip"] is True
        updated_checksums = updated_manifest["sha256"]
        assert len(updated_checksums) == 5
        primary = tensor_digest(load(old_generation / "model.pt"))
        assert primary == tensor_digest(load(new_generation / "model.pt"))
        owners = {}
        for rank in range(4):
            name = f"rank-{rank}.pt"
            matched_checksum = previous_manifest["sha256"][name] == updated_checksums[name]
            python_rng_equal = True
            if not matched_checksum:
                old_shard, new_shard = load(old_generation / name), load(new_generation / name)
                assert old_shard.keys() == new_shard.keys() == {
                    "optimizer", "torch_cpu_rng", "torch_device_rng", "mask_rng", "python_rng",
                }
                # The module-level Python RNG is captured for recovery but is
                # initialized independently by each worker process.
                rng = random.Random()
                original_python_rng = old_shard.pop("python_rng")
                updated_python_rng = new_shard.pop("python_rng")
                rng.setstate(original_python_rng)
                rng.setstate(updated_python_rng)
                python_rng_equal = original_python_rng == updated_python_rng
                for key, original in old_shard.items():
                    assert tensors_equal(original, new_shard[key]), f"rank {rank}: {key}"
            owners[str(rank)] = {
                "identical_archive_sha256": matched_checksum,
                "identical_optimizer_and_training_rng": True,
                "identical_python_rng": python_rng_equal,
            }
        report.update(checkpoint_model=primary, optimizer_and_rng_shards=owners)
    else:
        assert old_generation.samefile(new_generation)
        report["restored_existing_checkpoint"] = True
    Path(stage + ".verify.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(json.dumps(report), flush=True)


if __name__ == "__main__":
    main()

