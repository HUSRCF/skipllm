"""Hash trained parameters and optimizer shards after timing has finished."""

from contextlib import contextmanager
from functools import wraps
import hashlib
import json
from unittest.mock import patch

import torch
from torch.distributed.optim import ZeroRedundancyOptimizer


def tensor_digest(records):
    sha = hashlib.sha256()
    count = size = 0
    for key, tensor in records:
        if not tensor.is_contiguous():
            raise ValueError(f"Expected a contiguous state tensor for {key}")
        sha.update(json.dumps([key, str(tensor.dtype), list(tensor.shape)]).encode())
        raw = tensor.detach().reshape(-1).view(torch.uint8)
        for part in raw.split(16 << 20):
            sha.update(part.cpu().numpy())
        count += 1
        size += raw.numel()
    return {"sha256": sha.hexdigest(), "tensors": count, "bytes": size}


def parameters(optimizer):
    for group_index, group in enumerate(optimizer.param_groups):
        for param_index, param in enumerate(group["params"]):
            yield (group_index, param_index), param


@contextmanager
def final_state_scope(out, rank):
    step = ZeroRedundancyOptimizer.step
    trained = None
    updates = 0

    @wraps(step)
    def track(zero, *args, **kwargs):
        nonlocal trained, updates
        if trained is not None and zero is not trained:
            raise ValueError("Final-state audit expects a single ZeRO optimizer")
        trained = zero
        result = step(zero, *args, **kwargs)
        updates += 1
        return result

    with patch.object(ZeroRedundancyOptimizer, "step", track):
        yield
    if trained is None or not updates:
        raise RuntimeError("Final-state audit found no optimizer updates")
    torch.cuda.synchronize()
    local_state = ((key + (name,), value) for key, param in parameters(trained.optim)
                   for name, value in sorted(trained.optim.state.get(param, {}).items()))
    report = {"rank": rank, "updates": updates, "parameters": tensor_digest(parameters(trained)),
              "optimizer_shard": tensor_digest(local_state)}
    (out / f"final-state-rank{rank}.json").write_text(json.dumps(report, indent=2) + "\n")
