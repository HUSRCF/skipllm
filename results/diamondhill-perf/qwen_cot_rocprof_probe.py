"""Mark warmed offline CoT updates for rocprofv3 without changing the training entry."""

from contextlib import contextmanager
import ctypes
import os
from unittest.mock import patch

import torch

from native_reader_qwen35 import Qwen35ReaderLM
import native_reader_qwen35_pilot as pilot


def main():
    if os.getenv("COT_PROFILE_SPARSE") == "1":
        from qwen_cot_sparse_vocab_probe import main as train
    else:
        train = pilot.main
    first = int(os.environ.get("COT_PROFILE_FIRST_STEP", "33"))
    last = first + int(os.environ.get("COT_PROFILE_STEP_COUNT", "3")) - 1
    roctx = ctypes.CDLL("librocprofiler-sdk-roctx.so.1")
    roctx.roctxRangePushA.argtypes = [ctypes.c_char_p]
    roctx.roctxProfilerResume.argtypes = [ctypes.c_uint64]
    roctx.roctxProfilerPause.argtypes = [ctypes.c_uint64]
    active = False
    step = 0

    @contextmanager
    def mark(name):
        if not active:
            yield
            return
        roctx.roctxRangePushA(name)
        try:
            yield
        finally:
            roctx.roctxRangePop()

    def marked(entry, name):
        def run(*args, **kwargs):
            with mark(name):
                return entry(*args, **kwargs)
        return run

    loss_batch = pilot.loss_batch

    def loss(student, model, teacher, tokens, config, short_weight, *, training, dual, cached=None):
        nonlocal active, step
        if training:
            if config.accumulate != 1 or cached is None:
                raise ValueError("Trace the cached CoT entry with one microbatch per update")
            step += 1
            active = first <= step <= last
        if not active:
            return loss_batch(student, model, teacher, tokens, config, short_weight,
                              training=training, dual=dual, cached=cached)
        roctx.roctxProfilerResume(0)
        roctx.roctxRangePushA(f"cot_update:{step}".encode())
        with mark(b"forward"), patch.object(config, "compiled_terms", marked(config.compiled_terms, b"vocab_forward")):
            return loss_batch(student, model, teacher, tokens, config, short_weight,
                              training=training, dual=dual, cached=cached)

    optimizer_step = torch.optim.AdamW.step

    def update(optimizer, *args, **kwargs):
        nonlocal active
        with mark(b"adam"):
            result = optimizer_step(optimizer, *args, **kwargs)
        if active:
            torch.cuda.synchronize()
            roctx.roctxRangePop()
            roctx.roctxProfilerPause(0)
            active = False
        return result

    with (patch.object(pilot, "loss_batch", loss),
          patch.object(Qwen35ReaderLM, "write", marked(Qwen35ReaderLM.write, b"writer_forward")),
          patch.object(Qwen35ReaderLM, "write_packed", marked(Qwen35ReaderLM.write_packed, b"writer_forward")),
          patch.object(Qwen35ReaderLM, "read", marked(Qwen35ReaderLM.read, b"reader_forward")),
          patch.object(torch.Tensor, "backward", marked(torch.Tensor.backward, b"backward")),
          patch.object(torch.nn.utils, "clip_grad_norm_", marked(torch.nn.utils.clip_grad_norm_, b"clip")),
          patch.object(torch.optim.AdamW, "step", update)):
        train()


if __name__ == "__main__":
    main()
