"""Pin the ROCm GDN KKT tile in vLLM engine children for the rollout pilot."""

import os
import sys


if os.environ.get("SKIPLLM_ROCM_GDN_KKT_TILE") == "1" and any("spawn_main" in arg for arg in sys.orig_argv):
    from vllm.model_executor.layers.fla.ops.chunk_scaled_dot_kkt import chunk_scaled_dot_kkt_fwd_kernel

    tuner = chunk_scaled_dot_kkt_fwd_kernel.fn
    selected = [
        cfg for cfg in tuner.configs
        if cfg.kwargs["BK"] == 32 and cfg.num_warps == 4 and cfg.num_stages == 2
    ]
    if len(selected) != 1:
        raise RuntimeError("Expected one GDN KKT tile from the vLLM 0.23.0 config list")
    tuner.configs = selected
    print("GDN KKT pinned to BK=32, four warps and two stages", flush=True)
