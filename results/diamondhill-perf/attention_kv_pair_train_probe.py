"""Opt into the two-wave persistent dK/dV pair for B48 benchmark calls."""

import json
import os
import sys
from unittest.mock import patch

import torch

import ddp_probe
import native_reader_wave64_attention as wave64
from attention_kv_persistent_pair import persistent_pair


class PersistentKVDispatch:
    def __init__(self, original):
        self.original = original
        self.calls = 0

    def __getitem__(self, grid):
        def launch(query, *args, **kwargs):
            if query.shape != (48, 12, 1024, 64) or query.dtype != torch.bfloat16:
                return self.original[grid](query, *args, **kwargs)
            kernel = persistent_pair[grid](query, *args, 2, (2, 1, 1), (1, 1, 2),
                                           num_warps=2, num_stages=1, waves_per_eu=2)
            self.calls += 1
            return kernel

        return launch


def main():
    required = {"--benchmark", "--wave64-query-rope", "--wave64-split-query-mask"}
    if (not torch.version.hip or int(os.environ.get("WORLD_SIZE", "0")) != 1
            or not required.issubset(sys.argv)):
        raise SystemExit("Use the single-GCD ROCm split-query-mask benchmark")
    dispatch = PersistentKVDispatch(wave64.serial_heads_dkv)
    with patch.object(wave64, "serial_heads_dkv", dispatch):
        if "--probe-endpoint" in sys.argv:
            from packed_gqa_forward_train_probe import main as run_endpoint

            run_endpoint()
        else:
            ddp_probe.main()
    if not dispatch.calls:
        raise RuntimeError("The benchmark did not dispatch persistent B48 KV")
    print(json.dumps({"persistent_kv_b48_calls": dispatch.calls}), flush=True)


if __name__ == "__main__":
    main()
