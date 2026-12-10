"""Match AdamW schedules by training update and overlap final state writes with ZeRO."""

from contextlib import contextmanager
from functools import wraps
import time
from unittest.mock import patch

import torch
from torch.distributed.optim import ZeroRedundancyOptimizer


MODES = ("serial", "pipeline", "overlap")


@contextmanager
def crossover_scope(offset, warmup):
    original_step = ZeroRedundancyOptimizer.step
    original_sync = ZeroRedundancyOptimizer._sync_params
    records = []
    record = None

    @wraps(original_sync)
    def sync_params(zero):
        if record is not None and record["mode"] == "overlap":
            record["writes_in_flight_at_sync"] = not zero.optim.download.query()
        return original_sync(zero)

    @wraps(original_step)
    def step(zero, *args, **kwargs):
        nonlocal record
        index = len(records)
        mode = "pipeline" if index < warmup else MODES[(index - warmup + offset) % len(MODES)]
        optimizer = zero.optim
        optimizer.mode = mode
        record = dict(step=index + 1, mode=mode, writes_in_flight_at_sync=None)
        start = time.monotonic()
        try:
            result = original_step(zero, *args, **kwargs)
        finally:
            if mode == "overlap":
                # ZeRO has already queued work on the compute stream, which owns the BF16 writes.
                # Keep the FP32 CPU state complete at the public optimizer boundary.
                finish_start = time.monotonic()
                optimizer.drain_state_writes()
                record["state_drain_sec"] = time.monotonic() - finish_start
            optimizer.mode = "pipeline"
        torch.cuda.current_stream().synchronize()
        record["zero_sec"] = time.monotonic() - start
        records.append(record)
        record = None
        return result

    with (patch.object(ZeroRedundancyOptimizer, "step", step),
          patch.object(ZeroRedundancyOptimizer, "_sync_params", sync_params)):
        yield records
