"""Compare the paired Gate/Up epilogue through the real FineWeb trainer."""

import argparse
from collections import Counter
from contextlib import ExitStack
import json
import os
import sys
from unittest.mock import patch

import torch

import ddp_probe
from gate_up_paired_mfma_probe import constants, gate_up_paired, options
from native_reader_gpu_availability import check_timing_gpu
from native_reader_model import Block
from native_reader_wave64_ffn import _linear_gradients
from native_reader_wave64_swiglu import activate, backward as swiglu_backward
from streamed_vocab_probe import main as run_streamed_vocab


dispatches = Counter()
forward_observer = None
pipeline_stages = 2


@torch.library.custom_op("diamondhill_probe::paired_gate_up_swiglu", mutates_args=(), device_types="cuda")
def paired_gate_up(hidden: torch.Tensor, master: torch.Tensor, dense: torch.Tensor, forward_weight: torch.Tensor,
                   pairs: int) -> tuple[torch.Tensor, torch.Tensor]:
    rows = hidden.numel() // hidden.size(-1)
    if not hidden.is_contiguous() or forward_weight.stride(1) != 1 or rows % 512:
        raise ValueError("The paired projection requires contiguous tokens and row-major weights")
    packed = hidden.new_empty((*hidden.shape[:-1], 4096))
    if pairs:
        activated = hidden.new_empty((*hidden.shape[:-1], 2048))
        config = 64, pairs, 32, 4, pipeline_stages
        gate_up_paired[(rows // 64 * (2048 // pairs),)](
            hidden, forward_weight, packed, activated, **constants(rows, config, False, forward_weight.stride(0)),
            **options(config, hip=bool(torch.version.hip)),
        )
    else:
        torch.mm(hidden.view(rows, 768), forward_weight.T, out=packed.view(rows, 4096))
        activated = activate(packed)
    dispatches[rows] += 1
    if forward_observer is not None:
        forward_observer(hidden, forward_weight, packed, activated)
    return activated, packed


@paired_gate_up.register_fake
def fake_gate_up(hidden, master, dense, forward_weight, pairs):
    return hidden.new_empty((*hidden.shape[:-1], 2048)), hidden.new_empty((*hidden.shape[:-1], 4096))


def save_gate_up(ctx, inputs, output):
    hidden, master, dense, _, _ = inputs
    _, packed = output
    ctx.save_for_backward(hidden, dense, packed)
    ctx.master_dtype = master.dtype
    ctx.mark_non_differentiable(packed)


def gate_up_backward(ctx, activation_gradient, _):
    hidden, dense, packed = ctx.saved_tensors
    gradient = swiglu_backward(packed, activation_gradient)
    dinput, dweight = _linear_gradients(hidden, dense, gradient)
    return dinput, dweight.to(ctx.master_dtype), None, None, None


paired_gate_up.register_autograd(gate_up_backward, setup_context=save_gate_up)


def make_feed_forward(original, pairs):
    def feed_forward(block, x):
        layer = block.gate_up
        if (not torch.is_grad_enabled() or not torch.is_autocast_enabled("cuda")
                or torch.get_autocast_dtype("cuda") != torch.bfloat16
                or x.ndim != 3 or x.size(1) != 1024 or (layer.in_features, layer.out_features) != (768, 4096)):
            return original(block, x)
        hidden = block.ffn_norm(x).to(torch.bfloat16).contiguous()
        dense = layer._ffn_staged_dense if hasattr(layer, "_ffn_staged_dense") else layer.weight.detach().bfloat16()
        forward_weight = getattr(layer, "_ffn_staged_packed", dense)
        activated, _ = paired_gate_up(hidden, layer.weight, dense, forward_weight, pairs)
        return block.down(activated)

    return feed_forward


def main():
    global pipeline_stages

    parser = argparse.ArgumentParser(description=__doc__, add_help=False, allow_abbrev=False)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--probe-paired-gate-up", action="store_true")
    mode.add_argument("--probe-opaque-gate-up", action="store_true",
                      help="Keep separate GEMM and SwiGLU but use the paired probe's backward")
    parser.add_argument("--probe-gate-up-pairs", type=int, choices=(32, 64), default=64)
    parser.add_argument("--probe-gate-up-stages", type=int, choices=(1, 2, 3), default=2)
    parser.add_argument("--probe-gate-up-plus-query-delta", action="store_true")
    parser.add_argument("--probe-deterministic", action="store_true",
                        help="Use deterministic algorithms for the numerical audit")
    args, rest = parser.parse_known_args()
    if "--benchmark" not in rest or int(os.environ["WORLD_SIZE"]) != 1:
        parser.error("Use a single-GCD benchmark")
    if torch.version.hip and "--wave64-swiglu" not in rest:
        parser.error("Use the Wave64 activation as the ROCm control")
    if torch.version.hip and not torch.cuda.get_device_properties(0).gcnArchName.startswith("gfx90a"):
        parser.error("The ROCm probe targets gfx90a")
    if (args.probe_gate_up_plus_query_delta
            and (not torch.version.hip or not args.probe_paired_gate_up or "--wave64-split-query-mask" not in rest)):
        parser.error("Use paired Gate/Up with the ROCm split-query-mask path")
    if args.probe_deterministic:
        if not torch.version.hip and os.environ.get("CUBLAS_WORKSPACE_CONFIG") not in (":4096:8", ":16:8"):
            parser.error("Set CUBLAS_WORKSPACE_CONFIG for the deterministic CUDA probe")
        torch.use_deterministic_algorithms(True)
    use_probe = args.probe_paired_gate_up or args.probe_opaque_gate_up
    pairs = args.probe_gate_up_pairs if args.probe_paired_gate_up else 0
    pipeline_stages = args.probe_gate_up_stages
    original_feed_forward = Block.feed_forward
    original_init = Block.__init__

    def init_with_common_activation(block, *args, **kwargs):
        original_init(block, *args, **kwargs)
        # Both test arms use the same SwiGLU rounding as the ROCm path.
        if not torch.version.hip:
            block.ffn_activation = activate

    sys.argv = [sys.argv[0], *rest]
    check_timing_gpu()
    with ExitStack() as scope:
        scope.enter_context(patch.object(Block, "__init__", init_with_common_activation))
        if use_probe:
            scope.enter_context(patch.object(Block, "feed_forward", make_feed_forward(original_feed_forward, pairs)))
        if args.probe_gate_up_plus_query_delta:
            from attention_delta_train_probe import fused_delta_scope

            scope.enter_context(fused_delta_scope())
        if "--stream-vocab-joint" in rest:
            run_streamed_vocab()
        elif "--probe-endpoint" in rest:
            from packed_gqa_forward_train_probe import main as run_endpoint

            run_endpoint()
        else:
            ddp_probe.main()
    check_timing_gpu()
    if use_probe and not dispatches:
        raise RuntimeError("No training FFN exercised the probe")
    print(json.dumps({"gate_up_dispatches": dict(dispatches), "config_pairs": pairs, "pipeline_stages": pipeline_stages,
                      "deterministic": torch.are_deterministic_algorithms_enabled()}),
          flush=True)


if __name__ == "__main__":
    main()
