"""Run the vectorized, bitwise-tested SwiGLU in the full FineWeb workload."""

import json
from unittest.mock import patch

import torch

import ddp_probe
import native_reader_wave64_swiglu as native
from swiglu_vector_layout_probe import swiglu_vector
from swiglu_reciprocal_probe import swiglu_reciprocal


BATCHES = (32, 48)
DISPATCHES = dict.fromkeys(BATCHES, 0)


@torch.library.custom_op("diamondhill_probe::vector_swiglu", mutates_args=(), device_types="cuda")
def vector_swiglu(packed: torch.Tensor, mode: str) -> torch.Tensor:
    output = native.output_tensor(packed)
    rows = packed.size(0)
    count = output.numel()
    if mode in ("wide", "reciprocal"):
        block = 4096 if mode == "wide" else 2048
        native.swiglu_forward[(count // block,)](packed, output, count, 2048, block, num_warps=8)
    else:
        waves = 8 if rows == 32 else 4
        swiglu_vector[(count // 4096,)](
            packed, output, output, 2048, 4096, 4, waves, True, False, num_warps=waves,
        )
    DISPATCHES[rows] += 1
    return output


vector_swiglu.register_fake(lambda packed, mode: native.output_tensor(packed))


@torch.library.custom_op("diamondhill_probe::vector_swiglu_backward", mutates_args=(), device_types="cuda")
def vector_backward(packed: torch.Tensor, grad: torch.Tensor, mode: str) -> torch.Tensor:
    result = torch.empty_like(packed)
    if mode == "wide":
        count = grad.numel()
        native.swiglu_backward[(count // 4096,)](
            packed, grad.contiguous(), result, count, 2048, 4096, num_warps=8,
        )
    elif mode == "reciprocal":
        swiglu_reciprocal[(grad.numel() // 2048,)](
            packed, grad.contiguous(), result, 2048, 2048, True, num_warps=8,
        )
    else:
        swiglu_vector[(grad.numel() // 2048,)](
            packed, grad.contiguous(), result, 2048, 2048, 2, 4, True, True, num_warps=4,
        )
    return result


vector_backward.register_fake(lambda packed, grad, mode: torch.empty_like(packed))


def setup(ctx, inputs, output):
    packed, ctx.mode = inputs
    ctx.save_for_backward(packed)


def pullback(ctx, grad):
    return vector_backward(ctx.saved_tensors[0], grad, ctx.mode), None


vector_swiglu.register_autograd(pullback, setup_context=setup)


def main(run=ddp_probe.main, *, mode="vector"):
    original = native.activate

    def activate(packed):
        if (torch.is_grad_enabled() and packed.is_cuda and packed.dtype == torch.bfloat16
                and packed.ndim == 3 and packed.shape[1:] == (1024, 4096)
                and packed.size(0) in BATCHES and packed.is_contiguous()):
            return vector_swiglu(packed, mode)
        return original(packed)

    with patch.object(native, "activate", activate):
        run()
    if not all(DISPATCHES.values()):
        raise RuntimeError(f"Expected both production SwiGLU microbatches, got {DISPATCHES}")
    print(json.dumps({"vector_swiglu_batches": DISPATCHES, "wide_swiglu_tile": mode == "wide",
                      "reciprocal_swiglu": mode == "reciprocal"}), flush=True)


if __name__ == "__main__":
    main()
