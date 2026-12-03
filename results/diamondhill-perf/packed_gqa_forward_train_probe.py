"""Measure the packed GQA forward through the FineWeb trainer and existing pullback."""

import argparse
from contextlib import ExitStack
from functools import partial
import json
from pathlib import Path
import sys
from unittest.mock import patch

import torch

import ddp_probe
import native_reader_rope_attention as rope
import native_reader_wave64_attention as wave64
import native_reader_web_train as trainer
from gqa_query_split_probe import split_query
from packed_gqa_forward_probe import run


class SplitQueryDispatch:
    def __init__(self, original):
        self.original = original
        self.counts = {32: 0, 48: 0}

    def __getitem__(self, grid):
        def launch(*args, **kwargs):
            q = args[0]
            rest = args[7:]
            if (q.dtype != torch.bfloat16 or q.shape[1:] != (12, 1024, 64) or q.size(0) not in self.counts
                    or rest[:3] != (1024, 64, 1.4426950408889634)
                    or rest[8:] != (64, 32, True, True) or kwargs.get("pair_group") != 16
                    or not kwargs.get("reverse_tiles") or kwargs.get("rope_cos") is None
                    or kwargs.get("rope_sin") is None or kwargs.get("rope_first_fma")):
                return self.original[grid](*args, **kwargs)
            self.counts[q.size(0)] += 1
            split_query[(32, q.size(0) * 3)](*args[:7], kwargs["rope_cos"], kwargs["rope_sin"],
                                            *rest[3:8], 128, 32, 16, 1, num_warps=4, num_stages=1,
                                            matrix_instr_nonkdim=32, kpack=1, waves_per_eu=3)
        return launch


def main():
    parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    forward = parser.add_mutually_exclusive_group()
    forward.add_argument("--probe-forward-keys", type=int, choices=(32, 64))
    forward.add_argument("--probe-aot-shared-query", type=Path)
    parser.add_argument("--probe-forward-match", action="store_true")
    parser.add_argument("--probe-endpoint", type=Path)
    parser.add_argument("--probe-split-query", action="store_true")
    probe, remainder = parser.parse_known_args()
    if not torch.version.hip or not {"--benchmark", "--wave64-query-rope"} <= set(remainder):
        parser.error("The packed forward probe requires the fineweb ROCm fused-RoPE benchmark")
    use_forward = probe.probe_forward_keys is not None or probe.probe_aot_shared_query is not None
    if not use_forward and probe.probe_endpoint is None and not probe.probe_split_query:
        parser.error("Select a packed forward, a split query pullback, or a trained endpoint")
    config = (16, probe.probe_forward_keys, 4, 2, 32, 1, True, 1)
    dispatches = {32: 0, 48: 0}
    aot_configs = None
    if probe.probe_aot_shared_query is not None:
        from aotriton_shared_query_probe import run as run_shared_aot

        aot_configs = {}
        for batch in json.loads(probe.probe_aot_shared_query.read_text()):
            exact = [row for row in batch["candidates"] if row.get("exact_output") and row.get("exact_lse")
                     and row["config"][1] == 4 and row["config"][8] is True]
            if exact:
                aot_configs[batch["batch"]] = min(exact, key=lambda row: row["us"])["config"]
        if aot_configs.keys() != dispatches.keys():
            parser.error("Both microbatch sizes must have an exact shared-query forward configuration")

    def packed_forward(library, q, k, v, scale, *, sequence_output):
        if (q.dtype == torch.bfloat16 and q.size(0) in (32, 48)
                and q.shape[1:] == (12, 1024, 64) and k.shape[1:] == (3, 1024, 64)
                and scale == .125 and sequence_output):
            dispatches[q.size(0)] += 1
            if aot_configs is not None:
                return run_shared_aot(q, k, v, aot_configs[q.size(0)])
            return run(q, k, v, config, reference_epilogue=probe.probe_forward_match,
                       fusion=not probe.probe_forward_match)
        return rope.direct_forward(library, q, k, v, scale, sequence_output=sequence_output)

    sys.argv = [sys.argv[0], *remainder]
    with ExitStack() as scope:
        if probe.probe_split_query:
            query_dispatch = SplitQueryDispatch(wave64.tiled_dq)
            scope.enter_context(patch.object(wave64, "tiled_dq", query_dispatch))
        if use_forward:
            scope.enter_context(patch.object(rope, "query_rope_scope",
                                             partial(rope.query_rope_scope, forward=packed_forward)))
        if probe.probe_endpoint is not None:
            checkpoint = torch.load(probe.probe_endpoint, map_location="cpu", mmap=True, weights_only=True)
            design = checkpoint["design"]
            original_init = trainer.WebReader.init_weights
            source_step = checkpoint["step"]
            scale, fraction = trainer.schedule(source_step, design["compatible"]["warmup"],
                                               design["stable"], design["steps"])

            def init_from_endpoint(model):
                original_init(model)
                model.load_state_dict(checkpoint["model"], strict=True)

            class EndpointAdamW(torch.optim.AdamW):
                def __init__(self, *args, **kwargs):
                    super().__init__(*args, **kwargs)
                    self.load_state_dict(checkpoint["optimizer"])

            scope.enter_context(patch.object(trainer.WebReader, "init_weights", init_from_endpoint))
            scope.enter_context(patch.object(torch.optim, "AdamW", EndpointAdamW))
            scope.enter_context(patch.object(trainer, "schedule", lambda *_: (scale, fraction)))
            print(json.dumps({"source_step": source_step, "source_file": str(probe.probe_endpoint),
                              "lr_multiplier": scale, "short_weight": .25 - .15 * fraction}), flush=True)
        ddp_probe.main()
    if use_forward:
        if not all(dispatches.values()):
            raise RuntimeError("Both training microbatch sizes must exercise the selected forward")
        print(json.dumps({"packed_gqa_forward_dispatches": dispatches, "key_tile": probe.probe_forward_keys,
                          "reference_epilogue": probe.probe_forward_match, "aot_configs": aot_configs}), flush=True)
    if probe.probe_split_query:
        if not all(query_dispatch.counts.values()):
            raise RuntimeError("Both training microbatch sizes must exercise the query pullback")
        print(json.dumps({"split_query_dispatches": query_dispatch.counts}), flush=True)


if __name__ == "__main__":
    main()
