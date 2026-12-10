"""Exercise the output-head proxy and reject a non-ROCm launch before leasing GPUs."""

from pathlib import Path
import json
import sys
from unittest.mock import patch

import torch
from torch.nn.functional import linear

from qwen_replay_vocab import replay_vocabulary_projector
import qwen_native_skip_sft as sft


def main():
    torch.set_num_threads(1)
    torch.manual_seed(943)
    base = torch.randn(64, 32, dtype=torch.bfloat16)
    initial = torch.randn_like(base)
    hidden = [torch.randn(13, 32, dtype=torch.bfloat16) for _ in range(9)]
    cotangents = [torch.randn(13, 64) for _ in hidden]

    def gradients(fused):
        weight = base.clone().requires_grad_()
        weight.grad = initial.clone()
        inputs = [x.clone().requires_grad_() for x in hidden]
        project = replay_vocabulary_projector(weight) if fused else lambda x: linear(x, weight)
        outputs = [project(x) for x in inputs]
        sum((y.float() * g).sum() for y, g in zip(outputs, cotangents, strict=True)).backward()
        return (*outputs, weight.grad, *(x.grad for x in inputs))

    with patch("qwen_replay_vocab._accumulate_weight_gradient", lambda dy, h, dest: dest.add_(dy.T @ h)):
        assert all(torch.equal(a, b) for a, b in zip(gradients(False), gradients(True), strict=True))
    argv = ["qwen_native_skip_sft.py", "launch", "--mode", "dyn20_32", "--out", "unused",
            "--fused-replay-vocab-gradient"]
    with patch("sys.argv", argv):
        try:
            sft.main()
        except ValueError as error:
            assert str(error) == "--fused-replay-vocab-gradient requires --rocm"
        else:
            raise AssertionError("The launch option must require ROCm")
    record = dict(cpu_output_input_and_weight_gradients_exact=True, cpu_checked_chunks=len(hidden),
                  no_rocm_flag_fails_before_reservation=True)
    Path(sys.argv[1]).write_text(json.dumps(record, indent=2) + "\n")


if __name__ == "__main__":
    main()
