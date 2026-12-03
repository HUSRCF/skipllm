"""Read scratch and LDS usage for the stock FLA kernels actually launched on the 4B shapes."""

import argparse
import json
from pathlib import Path
import sys
from unittest.mock import patch

import torch
from triton import knobs
from triton.runtime.autotuner import Autotuner, Heuristics
from triton.runtime.jit import JITFunction
from fla.ops.gated_delta_rule import chunk_gated_delta_rule


def resources(batch):
    shape = (batch, 512, 32, 128)
    q, k, v = [torch.rand(shape, device="cuda", dtype=torch.bfloat16, requires_grad=True) for _ in range(3)]
    decay = -torch.rand(shape[:-1], device="cuda").requires_grad_()
    beta = torch.rand(shape[:-1], device="cuda", dtype=torch.bfloat16, requires_grad=True)
    upstream = torch.randn_like(v)

    def run():
        output, _ = chunk_gated_delta_rule(q, k, v, g=decay, beta=beta, use_qk_l2norm_in_kernel=True)
        torch.autograd.grad(output, (q, k, v, decay, beta), upstream)

    run()
    kernels = {}

    def launched(info):
        metadata = info.get()
        kernels[metadata["function"]] = {"name": metadata["name"]}

    with patch.object(knobs.runtime, "launch_enter_hook", launched):
        run()
    for name, module in tuple(sys.modules.items()):
        if not name.startswith("fla.") or module is None:
            continue
        for kernel in vars(module).values():
            while isinstance(kernel, (Autotuner, Heuristics)):
                kernel = kernel.fn
            if not isinstance(kernel, JITFunction):
                continue
            for compiled in kernel.device_caches[0][0].values():
                handle = getattr(compiled, "function", None)
                if handle in kernels:
                    kernels[handle].update(scratch_words=compiled.n_spills, registers=compiled.n_regs,
                                           lds_bytes=compiled.metadata.shared,
                                           waves=compiled.metadata.num_warps)
    return list(kernels.values())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    if not torch.version.hip or torch.cuda.device_count() != 1:
        parser.error("Select one ROCm GCD")
    torch.manual_seed(41)
    report = {"torch": str(torch.__version__), "device": torch.cuda.get_device_name(),
              "scans": {batch: resources(batch) for batch in (2, 4)}}
    args.out.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
