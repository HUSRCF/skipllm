"""Run the in-place exact fused loss in the standard FineWeb head."""

import argparse
from contextlib import contextmanager
import ctypes as ct
import json
import sys
from pathlib import Path
from unittest.mock import patch

import torch

import ddp_probe
from native_reader_web_vocab import PackedVocabularyCE


def run_training():
    if "--probe-endpoint" in sys.argv:
        import packed_gqa_forward_train_probe

        packed_gqa_forward_train_probe.main()
    else:
        ddp_probe.main()


@contextmanager
def fused_vocab_scope(path):
    library = ct.CDLL(str(path.resolve()))
    launch = library.partially_retained_vocab_ce
    launch.argtypes = (ct.c_void_p,) * 6 + (ct.c_int, ct.c_int, ct.c_void_p)
    launch.restype = ct.c_int
    dispatches = {8192: 0, 16384: 0}

    original = PackedVocabularyCE.row_gradient

    def row_gradient(self, logits, labels, coefficient, loss, stats):
        rows = logits.size(0)
        if rows not in dispatches or self.vocab != 50257 or logits.stride() != (50304, 1):
            return original(self, logits, labels, coefficient, loss, stats)
        stream = torch.cuda.current_stream(logits.device).cuda_stream
        pointer = logits.data_ptr()
        error = launch(pointer, labels.data_ptr(), coefficient.data_ptr(), loss.data_ptr(),
                       pointer, stats.data_ptr(), rows, 0, stream)
        if error:
            raise RuntimeError(f"Fused vocabulary loss returned HIP error {error}")
        dispatches[rows] += 1

    with patch.object(PackedVocabularyCE, "row_gradient", row_gradient):
        yield
    if not any(dispatches.values()):
        raise RuntimeError("The fused vocabulary loss did not execute")
    print(json.dumps({"fused_vocab_rows": dispatches}), flush=True)


def main(run=run_training):
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--probe-vocab-partial", type=Path, required=True)
    probe, arguments = parser.parse_known_args()
    if not torch.version.hip or torch.cuda.device_count() != 1 or "--benchmark" not in arguments:
        parser.error("Select one ROCm rank running the timed FineWeb benchmark")
    sys.argv[1:] = arguments
    with fused_vocab_scope(probe.probe_vocab_partial):
        run()

if __name__ == "__main__":
    main()
