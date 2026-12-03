"""Compare AMD LLVM instruction schedulers on the deployed attention gradients."""

import argparse
import json
import math
from pathlib import Path

import torch
import triton

from gemm_probe import time_operator
from native_reader_aotriton import load_library, setup_forward
from native_reader_wave64_attention import SERIAL_KV_SCHEDULE, make_delta, serial_heads_dkv, tiled_dq
from shared_scores_attention_probe import build_tensors


def probe(library, batch, pipeline):
    q, k, v, dy, out, lse = build_tensors(library, batch)
    delta = torch.empty_like(lse)
    make_delta[(32, batch * 12)](out, dy, delta, 1024, 64, out.stride(), dy.stride(), 32, num_warps=4)
    dq = q.new_empty((batch, 1024, 12, 64)).transpose(1, 2)
    phase = torch.randn(1024, 32, device=q.device, dtype=torch.float32)
    cos, sin = phase.cos().bfloat16(), phase.sin().bfloat16()
    outputs = dq, torch.empty_like(k), torch.empty_like(v)
    inputs = q, k, v, dy, lse, delta
    strides = tuple(t.stride() for t in (q, k, v, dy))
    group, cyclic = SERIAL_KV_SCHEDULE[batch]
    common = dict(num_warps=2, matrix_instr_nonkdim=32, kpack=1)

    def launch(direction, tune):
        hint, occupancy, stages = tune
        opts = dict(common, waves_per_eu=occupancy, schedule_hint=hint, num_stages=stages)
        if direction == "kv":
            return serial_heads_dkv[(32, batch * 3)](
                *inputs, *outputs[1:], *strides, *(t.stride() for t in outputs[1:]), group, cyclic, **opts)
        return tiled_dq[(64, batch * 3)](
            *inputs, dq, 1024, 64, math.log2(math.e), *strides, dq.stride(), 64, 32, True, True,
            pair_group=min(16, group), reverse_tiles=True, rope_cos=cos, rope_sin=sin, **opts)

    results = []
    for direction, base_occupancy in (("kv", 2), ("q", 3)):
        baseline = ("none", base_occupancy, 1)
        reference = outputs[1:] if direction == "kv" else outputs[:1]
        first = time_operator(lambda: launch(direction, baseline))
        expected = [tensor.clone(memory_format=torch.preserve_format) for tensor in reference]
        rows = []
        hints = ("none", "attention", "memory-bound-attention", "attention,memory-bound-attention")
        if pipeline:
            tunes = [(hint, base_occupancy, stages) for hint in (hints[0], hints[-1]) for stages in (2, 3)]
        else:
            tunes = [(hint, occupancy, 1) for hint in hints for occupancy in (0, 2, 3)]
        for hint, occupancy, stages in tunes:
            if (hint, occupancy, stages) == baseline:
                continue

            def candidate():
                return launch(direction, (hint, occupancy, stages))

            options = dict(direction=direction, schedule_hint=hint, occupancy=occupancy, stages=stages)
            try:
                kernel = candidate()
            except (triton.CompilationError, triton.OutOfResources, RuntimeError) as error:
                if type(error) is RuntimeError and "PassManager::run failed" not in str(error):
                    raise
                rows.append(dict(options, error=str(error)[-1400:]))
                print(json.dumps(rows[-1]), flush=True)
                continue
            differences = [int(torch.count_nonzero(a.view(torch.int16) != b.view(torch.int16)))
                           for a, b in zip(expected, reference)]
            rows.append(dict(options, us=time_operator(candidate), mismatches=differences,
                             regs=kernel.n_regs, spills=kernel.n_spills, lds=kernel.metadata.shared))
            print(json.dumps(rows[-1]), flush=True)
        last = time_operator(lambda: launch(direction, baseline))
        best = min((row for row in rows if not any(row.get("mismatches", (1,)))),
                   key=lambda row: row["us"], default=None)
        results.append(dict(direction=direction, baseline_us=[first, last], best_exact=best, trials=rows))
    return dict(batch=batch, operators=results)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--library", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--batch", type=int, choices=(32, 48), required=True)
    parser.add_argument("--pipeline", action="store_true")
    args = parser.parse_args()
    if not torch.version.hip or torch.cuda.device_count() != 1:
        parser.error("Select one ROCm GCD")
    torch.manual_seed(379)
    torch.set_num_threads(1)
    library = load_library(args.library)
    setup_forward(library)
    result = probe(library, args.batch, args.pipeline)
    args.out.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
