"""Tune the ordered, fused Reader KV pullback under concurrent FFN work."""

import argparse
import json
import statistics
from pathlib import Path

import torch
import triton

from gemm_probe import time_operator
from native_reader_aotriton import load_library, setup_forward
from native_reader_wave64_attention import SERIAL_KV_SCHEDULE, make_delta, serial_heads_dkv
from shared_scores_attention_probe import build_tensors


def measure(library, batch, reverse):
    q, k, v, upstream, out, lse = build_tensors(library, batch)
    delta = torch.empty_like(lse)
    initial = tuple(torch.randn_like(tensor) for tensor in (k, v))
    expected = tuple(torch.empty_like(tensor) for tensor in initial)
    actual = tuple(torch.empty_like(tensor) for tensor in initial)
    strides = tuple(tensor.stride() for tensor in (q, k, v, upstream, *actual))
    assert tuple(tensor.stride() for tensor in expected) == strides[-2:]
    make_delta[(32, batch * 12)](out, upstream, delta, 1024, 64, out.stride(),
                               upstream.stride(), 32, num_warps=4)

    # Use the input-gradient shapes of the packed Gate/Up and Down projections.
    rows = batch * 1024
    up_grad = q.new_empty((rows, 4096)).normal_()
    down_grad = q.new_empty((rows, 768)).normal_()
    up_weight = q.new_empty((4096, 768)).normal_()
    down_weight = q.new_empty((768, 2048)).normal_()
    up_input_grad = torch.empty_like(down_grad)
    down_input_grad = q.new_empty((rows, 2048))
    primary = torch.cuda.current_stream()
    secondary = torch.cuda.Stream()
    group, cyclic = SERIAL_KV_SCHEDULE[batch]
    standard = (group, cyclic, 2, 2)

    def launch(destination, setting):
        pairs, single_loop, warps, waves = setting
        return serial_heads_dkv[(32, batch * 3)](
            q, k, v, upstream, lse, delta, *destination, *strides, pairs, single_loop,
            accumulate=True, num_warps=warps, num_stages=1,
            matrix_instr_nonkdim=32, kpack=1, waves_per_eu=waves,
        )

    def reset(destination):
        for target, source in zip(destination, initial, strict=True):
            target.copy_(source)

    def ffn():
        torch.mm(up_grad, up_weight, out=up_input_grad)
        torch.mm(down_grad, down_weight, out=down_input_grad)

    def paired(destination, setting):
        secondary.wait_stream(primary)
        with torch.cuda.stream(secondary):
            launch(destination, setting)
        ffn()
        primary.wait_stream(secondary)

    def timings(destination, setting):
        # Adding the same update in the timing loop can eventually saturate BF16.
        # Three separately reset trials keep the reference and candidates aligned.
        isolated, concurrent = [], []
        for samples, work in ((isolated, launch), (concurrent, paired)):
            for _ in range(3):
                reset(destination)
                samples.append(time_operator(lambda: work(destination, setting)))
        return dict(isolated_us=statistics.median(isolated), concurrent_us=statistics.median(concurrent),
                    isolated_trials_us=isolated, concurrent_trials_us=concurrent)

    def mismatches():
        return [int((reference.view(torch.int16) != output.view(torch.int16)).count_nonzero())
                for reference, output in zip(expected, actual, strict=True)]

    def validate(setting):
        for buffer, mode in ((expected, standard), (actual, setting)):
            reset(buffer)
            launch(buffer, mode)
        return mismatches()

    start = timings(expected, standard)
    settings = [(group, cyclic, warps, waves) for warps in (1, 2, 4) for waves in (1, 2, 3, 4)]
    settings.extend((pairs, cyclic, 2, 2) for pairs in (4, 8, 16, 32, 48) if batch * 3 % pairs == 0)
    settings.extend((group, not cyclic, 2, waves) for waves in (1, 2, 3, 4))
    trials = []
    for setting in dict.fromkeys(reversed(settings) if reverse else settings):
        try:
            bits = validate(setting)
            kernel = launch(actual, setting)
            row = dict(mismatches=bits, vgpr=kernel.n_regs, spills=kernel.n_spills, lds=kernel.metadata.shared,
                       **timings(actual, setting))
        except (triton.CompilationError, triton.OutOfResources) as error:
            row = dict(error=f"{type(error).__name__}: {str(error)[:1000]}")
        trials.append(dict(config=setting, **row))
        print(json.dumps(trials[-1], allow_nan=False), flush=True)
    end = timings(expected, standard)
    checks = []
    exact = [row for row in trials if row.get("mismatches") == [0, 0] and row["config"] != standard]
    for candidate in sorted(exact, key=lambda row: row["concurrent_us"])[:3]:
        setting = candidate["config"]
        control_first = timings(expected, standard)
        first = timings(actual, setting)
        second = timings(actual, setting)
        control_last = timings(expected, standard)
        checks.append(dict(config=setting, order=("control", "candidate", "candidate", "control"),
                           timings=[control_first, first, second, control_last], mismatches=validate(setting)))

    return dict(batch=batch, standard=standard, baseline=[start, end], trials=trials, checks=checks,
                ffn_us=time_operator(ffn))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rows", type=int, choices=(32768, 49152), required=True)
    parser.add_argument("--library", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--reverse", action="store_true")
    args = parser.parse_args()
    if not torch.version.hip or torch.cuda.device_count() != 1:
        parser.error("Expose one ROCm GCD")
    torch.manual_seed(379)
    torch.set_num_threads(1)
    library = load_library(args.library)
    setup_forward(library)
    with torch.inference_mode():
        result = measure(library, args.rows // 1024, args.reverse)
    args.out.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
