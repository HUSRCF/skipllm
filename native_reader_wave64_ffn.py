"""gfx90a FFN forward with padded weight rows and the dense linear pullback."""

import csv
from types import MethodType

import torch
from torch.nn import functional as F


_ROW_PAD = 64
_MICROBATCHES = (32, 48)
_LINEARS = ((768, 4096), (2048, 768))


@torch.library.custom_op("diamondhill::padded_ffn_forward", mutates_args=(), device_types="cuda")
def padded_ffn_forward(inputs: torch.Tensor, dense_weight: torch.Tensor) -> torch.Tensor:
    outputs, width = dense_weight.shape
    packed = torch.empty_strided((outputs, width), (width + _ROW_PAD, 1),
                                 dtype=dense_weight.dtype, device=dense_weight.device)
    packed.copy_(dense_weight)
    result = torch.mm(inputs.reshape(-1, width), packed.T)
    return result.view(*inputs.shape[:-1], outputs)


@padded_ffn_forward.register_fake
def _fake_forward(inputs, dense_weight):
    return inputs.new_empty((*inputs.shape[:-1], dense_weight.size(0)))


def _save_context(ctx, inputs, output):
    ctx.save_for_backward(*inputs)


def _backward(ctx, gradient):
    inputs, weight = ctx.saved_tensors
    return _linear_gradients(inputs, weight, gradient)


def _linear_gradients(inputs, weight, gradient):
    rows = gradient.reshape(-1, weight.size(0))
    return (rows @ weight).reshape(inputs.shape), rows.T @ inputs.reshape(-1, weight.size(1))


padded_ffn_forward.register_autograd(_backward, setup_context=_save_context)


@torch.library.custom_op("diamondhill::staged_ffn_forward", mutates_args=(), device_types="cuda")
def staged_ffn_forward(
    inputs: torch.Tensor, master_weight: torch.Tensor, dense_weight: torch.Tensor, packed_weight: torch.Tensor
) -> torch.Tensor:
    outputs, width = master_weight.shape
    return torch.mm(inputs.reshape(-1, width), packed_weight.T).view(*inputs.shape[:-1], outputs)


@staged_ffn_forward.register_fake
def _fake_staged(inputs, master_weight, dense_weight, packed_weight):
    return _fake_forward(inputs, master_weight)


def _save_staged(ctx, inputs, output):
    hidden, master_weight, dense_weight, _ = inputs
    ctx.master_dtype = master_weight.dtype
    ctx.save_for_backward(hidden, dense_weight)


def _staged_backward(ctx, gradient):
    hidden, dense_weight = ctx.saved_tensors
    dinput, dweight = _linear_gradients(hidden, dense_weight, gradient)
    return dinput, dweight.to(ctx.master_dtype), None, None


staged_ffn_forward.register_autograd(_staged_backward, setup_context=_save_staged)


def _linear(layer, inputs):
    if (inputs.ndim == 3 and inputs.size(0) in _MICROBATCHES and inputs.size(1) == 1024
            and layer.bias is None and torch.is_grad_enabled() and torch.is_autocast_enabled("cuda")
            and torch.get_autocast_dtype("cuda") == torch.bfloat16):
        if hasattr(layer, "_ffn_staged_dense"):
            return staged_ffn_forward(inputs.bfloat16(), layer.weight, layer._ffn_staged_dense, layer._ffn_staged_packed)
        return padded_ffn_forward(inputs.bfloat16(), layer.weight.bfloat16())
    return F.linear(inputs, layer.weight, layer.bias)


def prepare_ffn(blocks):
    for block in blocks:
        for layer in (block.gate_up, block.down):
            if (layer.in_features, layer.out_features) in _LINEARS:
                layer.forward = MethodType(_linear, layer)


def stage_ffn_weights(blocks):
    """Allocate scratch buffers after model placement and return the per-update refresh."""
    weights, dense, packed = [], [], []
    for block in blocks:
        for layer in (block.gate_up, block.down):
            if (layer.in_features, layer.out_features) in _LINEARS:
                weight = layer.weight
                cast = torch.empty_like(weight, dtype=torch.bfloat16)
                padding = torch.empty_strided(weight.shape, (weight.size(1) + _ROW_PAD, 1),
                                              dtype=torch.bfloat16, device=weight.device)
                layer.register_buffer("_ffn_staged_dense", cast, persistent=False)
                layer.register_buffer("_ffn_staged_packed", padding, persistent=False)
                weights.append(weight)
                dense.append(cast)
                packed.append(padding)
    if not weights:
        raise ValueError("The model has no FFN projections eligible for gfx90a weight staging")

    @torch.no_grad()
    def refresh():
        torch._foreach_copy_(dense, weights)
        torch._foreach_copy_(packed, dense)

    refresh()
    return refresh


def check_tuning_table(path):
    with path.open(newline="") as stream:
        configurations = {row[1]: row[2] for row in csv.reader(stream)
                          if row and row[0] == "GemmTunableOp_BFloat16_TN"}
    for batch in _MICROBATCHES:
        rows = batch * 1024
        for width, outputs in _LINEARS:
            prefix = f"tn_{outputs}_{rows}_{width}_ld_"
            dense = configurations.get(f"{prefix}{width}_{width}_{outputs}", "")
            padded = configurations.get(f"{prefix}{width + _ROW_PAD}_{width}_{outputs}", "")
            if not dense.startswith("Gemm_Rocblas_") or padded != dense:
                raise ValueError(f"Expected matching rocBLAS solutions for the padded FFN GEMM {prefix}")
