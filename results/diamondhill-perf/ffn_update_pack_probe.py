"""Pack the gfx90a FFN weights once per optimizer update inside the timing window."""

import os
import sys
from types import MethodType

import torch
from torch.nn import functional as F

import ddp_probe
import native_reader_web_train as trainer


@torch.library.custom_op("diamondhill_probe::staged_ffn", mutates_args=(), device_types="cuda")
def staged_ffn(inputs: torch.Tensor, master: torch.Tensor, dense: torch.Tensor, padded: torch.Tensor) -> torch.Tensor:
    outputs, width = master.shape
    return torch.mm(inputs.reshape(-1, width), padded.T).view(*inputs.shape[:-1], outputs)


@staged_ffn.register_fake
def fake_staged_ffn(inputs, master, dense, padded):
    return inputs.new_empty((*inputs.shape[:-1], master.size(0)))


def save_staged(ctx, inputs, output):
    hidden, master, dense, _ = inputs
    ctx.master_dtype = master.dtype
    ctx.save_for_backward(hidden, dense)


def pullback(ctx, gradient):
    hidden, dense = ctx.saved_tensors
    rows = gradient.reshape(-1, dense.size(0))
    dinput = (rows @ dense).reshape(hidden.shape)
    dweight = rows.T @ hidden.reshape(-1, dense.size(1))
    return dinput, dweight.to(ctx.master_dtype), None, None


staged_ffn.register_autograd(pullback, setup_context=save_staged)


def staged_linear(layer, inputs):
    if (inputs.ndim == 3 and inputs.size(0) in (32, 48) and inputs.size(1) == 1024
            and torch.is_grad_enabled() and torch.is_autocast_enabled("cuda")
            and torch.get_autocast_dtype("cuda") == torch.bfloat16):
        dense = layer.staged_dense
        return staged_ffn(inputs.bfloat16(), layer.weight, dense, getattr(layer, "staged_padded", dense))
    return F.linear(inputs, layer.weight, layer.bias)


def prepare_staging(model, all_projections, *, native_ffn=False):
    stages = []
    padded_stages = []

    def stage(layer, pad):
        weight = layer.weight
        dense = torch.empty_like(weight, dtype=torch.bfloat16)
        layer.register_buffer("staged_dense", dense, persistent=False)
        if pad:
            padded = torch.empty_strided(weight.shape, (weight.size(1) + 64, 1),
                                         dtype=torch.bfloat16, device=weight.device)
            layer.register_buffer("staged_padded", padded, persistent=False)
            padded_stages.append((dense, padded))
        if isinstance(layer, torch.nn.Linear):
            layer.forward = MethodType(staged_linear, layer)
        stages.append((weight, dense))

    for block in model.blocks:
        if not native_ffn:
            for layer in (block.gate_up, block.down):
                if (layer.in_features, layer.out_features) not in ((768, 4096), (2048, 768)):
                    raise ValueError("The staged FFN probe expects the FineWeb d768 FFN")
                stage(layer, pad=True)
        if all_projections:
            for layer in (block.q, block.kv, block.out):
                if layer is not None:
                    stage(layer, pad=False)
    if all_projections:
        stage(model.bank_proj, pad=False)
        stage(model.embed, pad=False)
    return stages, padded_stages


def main():
    if (not torch.version.hip or "--wave64-padded-ffn" not in sys.argv or "--benchmark" not in sys.argv
            or "--resume-from" in sys.argv):
        raise ValueError("The staged FFN probe requires a fresh, timed ROCm padded-FFN run")
    original_ddp = trainer.DistributedDataParallel
    staging = None
    all_projections = os.environ.get("STAGE_ALL_PROJECTIONS") == "1"
    native_ffn = "--wave64-stage-ffn-weights" in sys.argv
    if native_ffn and not all_projections:
        raise ValueError("With native FFN staging, select the remaining projections")
    original_ce = trainer.PackedVocabularyCE

    def setup(model, *positional, **keywords):
        nonlocal staging
        staging = prepare_staging(model, all_projections, native_ffn=native_ffn)
        if all_projections:
            if not isinstance(model.streamed_ce, original_ce):
                raise ValueError("Projection staging requires the packed vocabulary path")
            model.streamed_ce.staged_weight = model.embed.staged_dense
        return original_ddp(model, *positional, **keywords)

    class StagedVocabularyCE(original_ce):
        def advance(self, hidden, weight, labels, chunk, scale, weight_gradient):
            if (hidden.is_cuda and torch.is_autocast_enabled("cuda")
                    and torch.get_autocast_dtype("cuda") == torch.bfloat16
                    and weight.size(0) == self.vocab and chunk in (8192, 16384)
                    and labels.is_contiguous() and labels.dtype == torch.int64):
                weight = self.staged_weight
            return super().advance(hidden, weight, labels, chunk, scale, weight_gradient)

    class StagedAdamW(torch.optim.AdamW):
        @torch.no_grad()
        def zero_grad(self, set_to_none=True):
            result = super().zero_grad(set_to_none=set_to_none)
            stages, padded_stages = staging
            source, dense = zip(*stages)
            torch._foreach_copy_(dense, source)
            if padded_stages:
                dense_from, padded = zip(*padded_stages)
                torch._foreach_copy_(padded, dense_from)
            return result

    trainer.DistributedDataParallel = setup
    if all_projections:
        trainer.PackedVocabularyCE = StagedVocabularyCE
    torch.optim.AdamW = StagedAdamW
    ddp_probe.main()


if __name__ == "__main__":
    main()
