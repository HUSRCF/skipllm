"""Run the vectorized, bitwise-tested SwiGLU in the full FineWeb workload."""

import json
from unittest.mock import patch

import torch

import ddp_probe
import native_reader_wave64_swiglu as native
from swiglu_vector_layout_probe import swiglu_vector


BATCHES = (32, 48)
DISPATCHES = dict.fromkeys(BATCHES, 0)


@torch.library.custom_op("diamondhill_probe::vector_swiglu", mutates_args=(), device_types="cuda")
def vector_swiglu(packed: torch.Tensor) -> torch.Tensor:
    output = native.output_tensor(packed)
    rows = packed.size(0)
    waves = 8 if rows == 32 else 4
    swiglu_vector[(output.numel() // 4096,)](
        packed, output, output, 2048, 4096, 4, waves, True, False, num_warps=waves,
    )
    DISPATCHES[rows] += 1
    return output


vector_swiglu.register_fake(native.output_tensor)


@torch.library.custom_op("diamondhill_probe::vector_swiglu_backward", mutates_args=(), device_types="cuda")
def vector_backward(packed: torch.Tensor, grad: torch.Tensor) -> torch.Tensor:
    result = torch.empty_like(packed)
    swiglu_vector[(grad.numel() // 2048,)](
        packed, grad.contiguous(), result, 2048, 2048, 2, 4, True, True, num_warps=4,
    )
    return result


vector_backward.register_fake(lambda packed, grad: torch.empty_like(packed))


def pullback(ctx, grad):
    return vector_backward(ctx.saved_tensors[0], grad)


vector_swiglu.register_autograd(pullback, setup_context=native.setup_context)


def main(run=ddp_probe.main):
    original = native.activate

    def activate(packed):
        if (torch.is_grad_enabled() and packed.is_cuda and packed.dtype == torch.bfloat16
                and packed.ndim == 3 and packed.shape[1:] == (1024, 4096)
                and packed.size(0) in BATCHES and packed.is_contiguous()):
            return vector_swiglu(packed)
        return original(packed)

    with patch.object(native, "activate", activate):
        run()
    if not all(DISPATCHES.values()):
        raise RuntimeError(f"Expected both production SwiGLU microbatches, got {DISPATCHES}")
    print(json.dumps({"vector_swiglu_batches": DISPATCHES}), flush=True)


if __name__ == "__main__":
    main()
