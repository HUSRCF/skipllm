"""Benchmark reuse of pre-scaled FP32 attention statistics in dQ and dK/dV."""

import argparse
import json
from pathlib import Path

import torch

from gemm_probe import time_operator
from native_reader_shared_gqa import shared_forward_from_source
from attention_wave64_stats_variant import packed_backward


def equal(actual, expected):
    return torch.equal(actual.view(torch.int16), expected.view(torch.int16))


def measure(shared_forward, batch, reverse):
    opts = dict(device="cuda", dtype=torch.bfloat16)
    q = torch.randn(batch, 12, 1024, 64, **opts)
    k = torch.randn(batch, 3, 1024, 64, **opts)
    v = torch.randn(batch, 1024, 2, 3, 64, **opts)[:, :, 1].transpose(1, 2)
    upstream = torch.randn(batch, 1024, 12, 64, **opts).transpose(1, 2)
    phase = torch.arange(1024, device=q.device, dtype=torch.float32).unsqueeze(-1)
    phase = phase * (10000 ** (-torch.arange(32, device=q.device) / 32))
    rope = (phase.cos().bfloat16(), phase.sin().bfloat16())

    def backward(stats_mode):
        return packed_backward(q, k, v, out, upstream, lse, serial_kv=True, query_rope=rope,
                               split_query_mask=True, stats_mode=stats_mode)

    out, lse = shared_forward(None, q, k, v, .125, sequence_output=True)
    expected = backward(0)
    before = time_operator(lambda: backward(0))
    order = (2, 1) if reverse else (1, 2)
    trials = {}
    for mode in order:
        result = backward(mode)
        trials[mode] = dict(us=time_operator(lambda: backward(mode)),
                            exact=dict(zip(("dq", "dk", "dv"),
                                           (equal(a, b) for a, b in zip(result, expected, strict=True)), strict=True)))

    after = time_operator(lambda: backward(0))
    # Verify the same math for unusually sharp softmax and signed-zero gradients.
    q[:, :, ::127] *= 12
    upstream[:, :, ::73] = -0.0
    out, lse = shared_forward(None, q, k, v, .125, sequence_output=True)
    expected = backward(0)
    for mode in order:
        result = backward(mode)
        trials[mode]["stress_exact"] = dict(zip(("dq", "dk", "dv"),
                                                (equal(a, b) for a, b in zip(result, expected, strict=True)),
                                                strict=True))
    return dict(batch=batch, rows=batch * 1024, baseline_us=[before, after], alternatives=trials)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rows", type=int, choices=(32768, 49152), required=True)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--reverse", action="store_true")
    args = parser.parse_args()
    if not torch.version.hip or torch.cuda.device_count() != 1:
        parser.error("Expose one ROCm GCD")
    torch.manual_seed(379)
    torch.set_num_threads(1)
    with torch.inference_mode():
        output = measure(shared_forward_from_source(args.source), args.rows // 1024, args.reverse)
    args.out.write_text(json.dumps(output, indent=2, allow_nan=False) + "\n")
    print(json.dumps(output, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
