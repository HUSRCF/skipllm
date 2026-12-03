"""Compare causal GQA forward and backward at the Native Reader training shape."""

import argparse
import json
from pathlib import Path

import torch
from torch.nn import functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel

from wave64_matmul_probe import time_operator


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--backend", choices=("aotriton", "expanded", "groups", "flash-attn",
                                               "flex", "flex-packed"), required=True)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--context", type=int, default=1024)
    parser.add_argument("--contiguous-input", action="store_true")
    parser.add_argument("--eager-timing", action="store_true")
    args = parser.parse_args()
    torch.manual_seed(379)
    torch.set_num_threads(1)
    if torch.cuda.device_count() != 1 or not torch.version.hip:
        raise RuntimeError("Select one ROCm GCD")

    def tensor(heads, contiguous):
        x = torch.randn(args.batch, args.context, heads, 64, device="cuda", dtype=torch.bfloat16).transpose(1, 2)
        return (x.contiguous() if contiguous else x).requires_grad_(True)

    query, key, value = tensor(12, True), tensor(3, True), tensor(3, False)
    upstream = torch.randn_like(query)

    def scaled(expand=False):
        if expand:
            return F.scaled_dot_product_attention(query, key.repeat_interleave(4, dim=1),
                                                  value.repeat_interleave(4, dim=1), is_causal=True)
        return F.scaled_dot_product_attention(query, key, value, is_causal=True, enable_gqa=True)

    info = {}
    if args.backend == "flash-attn":
        from flash_attn import flash_attn_func
        from flash_attn.flash_attn_interface import flash_attn_gpu

        info["implementation"] = flash_attn_gpu.__name__

        def candidate():
            ordered = (item.transpose(1, 2) for item in (query, key, value))
            if args.contiguous_input:
                ordered = (item.contiguous() for item in ordered)
            return flash_attn_func(*ordered, causal=True).transpose(1, 2)
    elif args.backend in ("flex", "flex-packed"):
        from torch.nn.attention.flex_attention import create_block_mask, flex_attention

        group = 4 if args.backend == "flex-packed" else 1

        def causal_mask(batch, head, q_index, kv_index):
            return q_index // group >= kv_index

        mask = create_block_mask(causal_mask, 1, 1, group * args.context, args.context, device="cuda")
        attention = torch.compile(flex_attention, fullgraph=True, dynamic=False,
                                  options={"triton.cudagraphs": False})

        def candidate():
            if group == 1:
                return attention(query, key, value, block_mask=mask, enable_gqa=True)
            batch, _, context, width = query.shape
            packed = query.reshape(batch, 3, group, context, width).transpose(2, 3)
            packed = packed.reshape(batch, 3, context * group, width)
            output = attention(packed, key, value, block_mask=mask)
            return output.reshape(batch, 3, context, group, width).transpose(2, 3).reshape(query.shape)
    elif args.backend == "groups":
        def candidate():
            batch, _, context, width = query.shape
            groups = query.reshape(batch * 3, 4, context, width)
            shared_shape = (batch * 3, 1, context, width)
            output = F.scaled_dot_product_attention(groups, key.reshape(shared_shape), value.reshape(shared_shape),
                                                    is_causal=True, enable_gqa=True)
            return output.reshape(query.shape)
    else:
        def candidate():
            return scaled(expand=args.backend == "expanded")

    def update(compute):
        result = compute()
        grad = torch.autograd.grad(result, (query, key, value), upstream)
        return result, *grad

    with sdpa_kernel(SDPBackend.FLASH_ATTENTION):
        reference, result = update(scaled), update(candidate)
        differences = {}
        for name, before, after in zip(("out", "dq", "dk", "dv"), reference, result, strict=True):
            a, b = before.float(), after.float()
            error = ((a - b).norm() / a.norm()).item()
            if not b.isfinite().all().item() or error > .025:
                raise ValueError(f"{name} fails the BF16 check, relative L2 {error}")
            differences[name] = error
        del reference, result
        timer = time_operator
        if args.eager_timing:
            from gemm_probe import time_operator as eager_time_operator

            timer = eager_time_operator
        info.update(backend=args.backend, device=torch.cuda.get_device_name(), batch=args.batch,
                    context=args.context, dtype="bfloat16", q_heads=12, kv_heads=3, head_dim=64,
                    contiguous_input=args.contiguous_input,
                    eager_timing=args.eager_timing, forward_us=timer(candidate),
                    forward_backward_us=timer(lambda: update(candidate)), relative_l2=differences)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(info, indent=2) + "\n")
    print(json.dumps(info), flush=True)


if __name__ == "__main__":
    main()
