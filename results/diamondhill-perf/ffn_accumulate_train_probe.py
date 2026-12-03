"""Accumulate BF16 FFN weight gradients directly into single-GCD FP32 buffers."""

import json
import os
import sys
from unittest.mock import patch

import torch

import ddp_probe
import native_reader_wave64_ffn as ffn


def accumulate(destination, partial, first):
    if first:
        destination.copy_(partial)
    else:
        destination.add_(partial)


def run_backward(hidden, dense, gradient, destination, first):
    dinput, partial = ffn._linear_gradients(hidden, dense, gradient)
    accumulate(destination, partial, first)
    return dinput


@torch.library.custom_op("diamondhill_probe::accumulate_ffn_backward", mutates_args=("destination",),
                         device_types="cuda")
def accumulate_backward(hidden: torch.Tensor, dense: torch.Tensor, gradient: torch.Tensor,
                        destination: torch.Tensor, first: bool) -> torch.Tensor:
    return run_backward(hidden, dense, gradient, destination, first)


accumulate_backward.register_fake(lambda hidden, dense, gradient, destination, first: torch.empty_like(hidden))


@torch.library.custom_op("diamondhill_probe::accumulate_ffn_forward", mutates_args=(), device_types="cuda")
def accumulate_forward(hidden: torch.Tensor, dense: torch.Tensor, padded: torch.Tensor,
                       destination: torch.Tensor, first: bool) -> torch.Tensor:
    outputs, width = dense.shape
    return torch.mm(hidden.reshape(-1, width), padded.T).view(*hidden.shape[:-1], outputs)


accumulate_forward.register_fake(lambda hidden, dense, padded, destination, first: ffn._fake_forward(hidden, dense))


def save_forward(ctx, inputs, output):
    hidden, dense, _, destination, first = inputs
    ctx.save_for_backward(hidden, dense)
    ctx.destination, ctx.first = destination, first


def pullback(ctx, gradient):
    hidden, dense = ctx.saved_tensors
    return accumulate_backward(hidden, dense, gradient, ctx.destination, ctx.first), None, None, None, None


accumulate_forward.register_autograd(pullback, setup_context=save_forward)


class DirectGradients:
    def __init__(self, *, keep_tail):
        self.buffers = []
        self.keep_tail = keep_tail
        self.first = True
        self.updates = 0

    def install(self, blocks, prepare):
        refresh = prepare(blocks)
        for block in blocks[:-self.keep_tail]:
            for layer in (block.gate_up, block.down):
                if not hasattr(layer, "_ffn_staged_packed") or layer.weight.dtype != torch.float32:
                    raise ValueError("The direct gradient probe requires staged FP32-master FFNs")
                destination = torch.empty_like(layer.weight)
                layer.register_buffer("_direct_gradient", destination, persistent=False)
                self.buffers.append((layer.weight, destination))
                original = layer.forward

                def linear(hidden, *, layer=layer, original=original):
                    if not torch.is_grad_enabled():
                        return original(hidden)
                    if (hidden.shape[0] not in (32, 48) or hidden.shape[1] != 1024
                            or not torch.is_autocast_enabled("cuda")
                            or torch.get_autocast_dtype("cuda") != torch.bfloat16):
                        raise ValueError("Unexpected direct FFN accumulation layout")
                    return accumulate_forward(hidden.bfloat16(), layer._ffn_staged_dense,
                                              layer._ffn_staged_packed, layer._direct_gradient, self.first)

                layer.forward = linear

        def prepare_update():
            self.first = True
            return refresh()

        return prepare_update

    def next_microbatch(self, model, original, *args, **kwargs):
        result = original(model, *args, **kwargs)
        self.first = False
        return result

    def clip(self, parameters, maximum, *args, **kwargs):
        if not self.buffers or self.first:
            raise RuntimeError("The direct FFN gradient path did not run before clipping")
        for weight, destination in self.buffers:
            if weight.grad is not None:
                raise RuntimeError("A direct FFN weight also received an autograd gradient")
            weight.grad = destination
        self.updates += 1
        return self.clip_reference(parameters, maximum, *args, **kwargs)


def main(run=ddp_probe.main):
    argv = sys.argv[1:]
    if (not torch.version.hip or os.environ.get("WORLD_SIZE") != "1"
            or not {"--probe-bypass-single-rank-ddp", "--wave64-stage-ffn-weights", "--dynamic"}.issubset(argv)):
        raise ValueError("Select a single-rank staged dynamic run without DDP reduction")
    direct = DirectGradients(keep_tail=3)
    original = ddp_probe.trainer.WebReader.forward
    prepare = ffn.stage_ffn_weights
    direct.clip_reference = torch.nn.utils.clip_grad_norm_

    def forward(model, *args, **kwargs):
        if not model.training or not torch.is_grad_enabled():
            return original(model, *args, **kwargs)
        return direct.next_microbatch(model, original, *args, **kwargs)

    with (torch._dynamo.config.patch(recompile_limit=24),
          patch.object(ffn, "stage_ffn_weights", lambda blocks: direct.install(blocks, prepare)),
          patch.object(ddp_probe.trainer.WebReader, "forward", forward),
          patch.object(torch.nn.utils, "clip_grad_norm_", direct.clip)):
        run()
    print(json.dumps({"gradients": len(direct.buffers), "updates": direct.updates}), flush=True)


if __name__ == "__main__":
    main()
