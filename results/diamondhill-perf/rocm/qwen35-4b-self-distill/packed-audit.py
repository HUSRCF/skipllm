"""Compare the rectangular and varlen Middle on identical Writer states and routes."""

import argparse
from pathlib import Path

import numpy as np
import torch

from native_reader_gpu_availability import check_timing_gpu
from native_reader_qwen35_pilot import configure_delta_kernel, configure_fla_convolution, write_json
from native_reader_qwen35_pilot_speed import load_text_teacher
from qwen_native_skip import NativeSkipLM


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("model", "fixture", "out"):
        parser.add_argument(f"--{name}", required=True, type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.manual_seed(41)
    check_timing_gpu()
    teacher = load_text_teacher(args.model)
    configure_delta_kernel(teacher, "native", pack_writer=True)
    student = NativeSkipLM(teacher, "dyn20_32").cuda().bfloat16().eval()
    configure_fla_convolution(teacher, student)
    fixture = np.load(args.fixture, allow_pickle=False)
    rows = torch.from_numpy(fixture["dev_tokens"][:4].astype(np.int64)).cuda()
    labels = torch.from_numpy(fixture["dev_labels"][:4].astype(np.int64)).cuda()
    prompts = torch.from_numpy(fixture["dev_prompts"][:4]).cuda()
    with torch.autocast("cuda", dtype=torch.bfloat16):
        hidden, position, positions, scores = student.forward_writer(rows)
        mask = student.build_auto_active_mask(hidden, hidden, scores, prompts,
                                              dict(labels=labels, deep_rate=.30, use_router=True, noise_std=0.))
        full = student.forward_interleaved_from_writer(hidden, position, positions, mask)
        student.pack_middle = True
        packed = student.forward_interleaved_from_writer(hidden, position, positions, mask)
        modified = hidden.clone()
        modified[0, 0] += 1
        isolated = student.forward_interleaved_from_writer(modified, position, positions, mask)
    check_timing_gpu()
    valid = labels != -100
    a, b = full[valid].float(), packed[valid].float()
    diff = (a - b).abs()
    write_json(args.out, dict(device=torch.cuda.get_device_name(), selected_rows=mask.sum(1).tolist(),
                             supervised=int(valid.sum()), max_abs=float(diff.max()), mean_abs=float(diff.mean()),
                             relative_l2=float(diff.norm() / a.norm()),
                             allclose_1e5=bool(torch.allclose(a, b, rtol=1e-5, atol=1e-5)),
                             other_rows_exact=bool(torch.equal(packed[1:], isolated[1:]))))


if __name__ == "__main__":
    main()
