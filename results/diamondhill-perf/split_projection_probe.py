"""Compare BF16 Native Reader GEMMs over contiguous row tiles with the tuned full GEMM."""

import argparse
import json
from pathlib import Path

import torch
from torch.cuda import tunable

from gemm_probe import check_fp32, time_operator


def load_tables(tables):
    tunable.enable(True)
    tunable.tuning_enable(False)
    for path in tables:
        if not tunable.read_file(str(path)):
            raise ValueError(f"Cannot read {path}")


def probe(rows):
    for name, width, outputs, count in (("query/out", 768, 768, 52), ("kv", 768, 384, 19),
                                        ("gate/up", 768, 4096, 26), ("down", 2048, 768, 26)):
        hidden = torch.randn(rows, width, device="cuda", dtype=torch.bfloat16)
        weight = torch.randn(outputs, width, device="cuda", dtype=torch.bfloat16)
        upstream = torch.randn(rows, outputs, device="cuda", dtype=torch.bfloat16)
        for direction, left, right in (("forward", hidden, weight.T), ("dx", upstream, weight)):
            buffer = torch.empty((rows, right.size(1)), device=left.device, dtype=left.dtype)
            results = []
            for tile in (rows, rows // 2, rows // 4, rows // 8):
                tiles = tuple(zip(left.split(tile), buffer.split(tile), strict=True))

                def gemms():
                    for x, out in tiles:
                        torch.mm(x, right, out=out)
                    return buffer

                results.append(dict(tile=tile, us=time_operator(gemms), relative_l2=check_fp32(buffer, left, right)))
            yield dict(shape=name, direction=direction, calls_per_update=count, results=results)

        left, right = upstream.T, hidden
        reference = left @ right
        baseline_us = time_operator(lambda: left @ right)
        result = dict(shape=name, direction="dw", calls_per_update=count, results=[
            dict(tile=rows, us=baseline_us, relative_l2=check_fp32(reference, left, right)),
        ])
        try:
            torch.mm(left[:, :16], right[:16], out_dtype=torch.float32)
        except (TypeError, RuntimeError, NotImplementedError) as error:
            result["float32_output_unavailable"] = str(error).splitlines()[0]
            yield result
            continue
        for tile in (rows // 2, rows // 4, rows // 8):
            pieces = tuple(zip(left.split(tile, dim=1), right.split(tile), strict=True))

            def reduce_products():
                part, other = pieces[0]
                total = torch.mm(part, other, out_dtype=torch.float32)
                for part, other in pieces[1:]:
                    total.add_(torch.mm(part, other, out_dtype=torch.float32))
                return total.to(torch.bfloat16)

            value = reduce_products()
            result["results"].append(dict(tile=tile, us=time_operator(reduce_products),
                                          relative_l2=check_fp32(value, left, right)))
        yield result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--table", type=Path, nargs="+", required=True)
    args = parser.parse_args()
    if not torch.version.hip or torch.cuda.device_count() != 1:
        parser.error("Select one ROCm GCD")
    torch.set_num_threads(1)
    torch.manual_seed(379)
    load_tables(args.table)
    report = dict(torch=str(torch.__version__), hip=torch.version.hip, tables=list(map(str, args.table)), rows=[])
    for result in probe(32768):
        report["rows"].append(result)
        print(json.dumps(result, allow_nan=False), flush=True)
        args.out.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
