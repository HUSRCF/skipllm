"""Use fused softmax-delta preparation in the single-GCD FineWeb benchmark."""

from collections import Counter
from contextlib import contextmanager
import json
import os
import sys
from unittest.mock import patch

import torch

import ddp_probe
import native_reader_rope_attention as rope_attention
from native_reader_wave64_attention import packed_backward


@contextmanager
def fused_delta_scope(*, schedule=False):
    original = rope_attention.query_rope_scope
    dispatches = Counter()

    def fused_backward(query, *args, **kwargs):
        result = packed_backward(query, *args, fuse_query_delta=not schedule, schedule_delta=schedule, **kwargs)
        dispatches[query.size(0)] += 1
        return result

    def fused_scope(library, **kwargs):
        return original(library, gradient=fused_backward, **kwargs)

    with patch.object(rope_attention, "query_rope_scope", fused_scope):
        yield
    if not dispatches:
        raise RuntimeError("The benchmark did not dispatch the delta variant")
    key = "scheduled_query_delta_dispatches" if schedule else "fused_query_delta_dispatches"
    print(json.dumps({key: dispatches}), flush=True)


def main():
    required = {"--benchmark", "--wave64-query-rope", "--wave64-split-query-mask"}
    if (not torch.version.hip or int(os.environ.get("WORLD_SIZE", "0")) != 1
            or not required.issubset(sys.argv)):
        raise SystemExit("Use the single-GCD ROCm split-query-mask benchmark")
    scheduled = "--probe-schedule-delta" in sys.argv
    if scheduled:
        sys.argv.remove("--probe-schedule-delta")
    with fused_delta_scope(schedule=scheduled):
        if "--probe-endpoint" in sys.argv:
            from packed_gqa_forward_train_probe import main as run_endpoint

            run_endpoint()
        else:
            ddp_probe.main()


if __name__ == "__main__":
    main()
