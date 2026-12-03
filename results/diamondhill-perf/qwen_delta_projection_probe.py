"""Compare grouped input projections for the Qwen 0.8B Gated DeltaNet."""

import argparse
import json
from pathlib import Path

import torch
from torch.cuda import tunable
from torch.nn import functional as F

from gemm_probe import time_operator


WIDTHS = (6144, 2048, 16, 16)
GROUPS = {
    "separate": ((0,), (1,), (2,), (3,)),
    "gates": ((0,), (1,), (2, 3)),
    "large": ((0, 1), (2,), (3,)),
    "large-and-gates": ((0, 1), (2, 3)),
    "all": ((0, 1, 2, 3),),
}


def projection(hidden, weights, groups):
    outputs = []
    for group in groups:
        if len(group) == 1:
            outputs.append(F.linear(hidden, weights[group[0]]))
        else:
            buffer = torch.cat([weights[i].bfloat16() for i in group])
            output = F.linear(hidden, buffer)
            outputs.extend(value.contiguous() for value in output.split([WIDTHS[i] for i in group], dim=-1))
    return tuple(outputs)


def run(rows):
    hidden = torch.randn((rows, 1024), device="cuda").requires_grad_()
    weights = [(torch.randn((count, 1024), device="cuda") * .025).requires_grad_() for count in WIDTHS]
    upstream = [torch.randn((rows, count), device="cuda", dtype=torch.bfloat16) for count in WIDTHS]
    teacher_hidden = hidden.detach().bfloat16()
    teacher_weights = [value.detach().bfloat16() for value in weights]
    results = []
    baseline = None
    for key, group in GROUPS.items():
        def project(x, values):
            return projection(x, values, group)

        compiled = torch.compile(project, fullgraph=True, dynamic=False)

        def train_step():
            with torch.autocast("cuda", dtype=torch.bfloat16):
                y = compiled(hidden, weights)
            dx, *dw = torch.autograd.grad(y, (hidden, *weights), grad_outputs=upstream)
            return (*y, dx, *dw)

        def teacher_step():
            with torch.no_grad():
                return compiled(teacher_hidden, teacher_weights)

        actual = train_step()
        if baseline is None:
            baseline = tuple(value.detach() for value in actual)
        errors = [float((a.detach().float() - b.float()).norm() / b.float().norm())
                  for a, b in zip(actual, baseline, strict=True)]
        exact = [torch.equal(a, b) for a, b in zip(actual, baseline, strict=True)]
        teacher = teacher_step()
        ref_teacher = [F.linear(teacher_hidden[:64].float(), w.float()) for w in teacher_weights]
        teacher_error = [
            float((actual[:64].float() - expected).norm() / expected.norm())
            for actual, expected in zip(teacher, ref_teacher, strict=True)
        ]
        result = {"group": key, "student_forward_backward_us": time_operator(train_step),
                  "teacher_forward_us": time_operator(teacher_step),
                  "relative_l2_outputs_dx_dw": errors, "exact_outputs_dx_dw": exact,
                  "sample_teacher_fp32_relative_l2": teacher_error}
        if key != "separate":
            staged = tuple(torch.cat([teacher_weights[i] for i in indices])
                           if len(indices) > 1 else teacher_weights[indices[0]] for indices in group)

            @torch.compile(fullgraph=True, dynamic=False)
            def frozen(x, packed):
                outputs = []
                for indices, weight in zip(group, packed, strict=True):
                    projected = F.linear(x, weight)
                    if len(indices) > 1:
                        outputs.extend(value.contiguous() for value in projected.split(
                            [WIDTHS[i] for i in indices], dim=-1))
                    else:
                        outputs.append(projected)
                return tuple(outputs)

            def frozen_step():
                with torch.no_grad():
                    return frozen(teacher_hidden, staged)

            frozen_outputs = frozen_step()
            result["teacher_prepacked_us"] = time_operator(frozen_step)
            result["teacher_prepacked_matches_unstaged"] = all(
                torch.equal(a, b) for a, b in zip(frozen_outputs, teacher, strict=True))
        results.append(result)
        print(json.dumps({"rows": rows, **results[-1]}, allow_nan=False), flush=True)
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--rows", type=int, nargs="+", default=(4096, 2048))
    parser.add_argument("--tuning", type=Path)
    args = parser.parse_args()
    if not torch.version.hip or torch.cuda.device_count() != 1:
        parser.error("Select one ROCm GCD")
    torch.manual_seed(379)
    torch.backends.cuda.preferred_blas_library("cublaslt")
    if args.tuning is not None:
        tunable.enable(True)
        tunable.tuning_enable(False)
        tunable.set_filename("/dev/null")
        if not tunable.read_file(str(args.tuning)):
            raise ValueError(f"Could not load {args.tuning}")
    with torch._dynamo.config.patch(recompile_limit=32):
        report = {rows: run(rows) for rows in dict.fromkeys(args.rows)}
    args.out.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
