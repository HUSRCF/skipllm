import argparse
import json
from collections import Counter
from pathlib import Path

from ddp_overlap_trace import interval, read_csv
from web_kernel_budget import category


def summarize(run):
    totals = []
    rank_by_pid = {row["pid"]: row["rank"] for row in
                   (json.loads(path.read_text()) for path in (run / "ranks").glob("rank-*.json"))}
    for path in sorted((run / "trace").rglob("*_kernel_trace.csv")):
        prefix = path.name.removesuffix("_kernel_trace.csv")
        if int(prefix) not in rank_by_pid:
            continue
        markers = read_csv(path.with_name(prefix + "_marker_api_trace.csv"))
        steps = [row for row in markers if row["Function"].startswith("training_step:")]
        kernels = read_csv(path)
        for marker in steps:
            step = int(marker["Function"].split(":", 1)[1])
            begin, end = interval(marker)
            time_ms = Counter()
            for kernel in kernels:
                start, finish = interval(kernel)
                if begin <= start < end:
                    name = kernel["Kernel_Name"]
                    key = "rccl" if name.lower().startswith(("nccl", "rccl")) else category(name)
                    time_ms[key] += (finish - start) / 1e6
            totals.append({"rank": rank_by_pid[int(prefix)], "step": step, "ms_by_category": dict(time_ms)})
    return totals


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("run", type=Path)
    args = parser.parse_args()
    print(json.dumps(summarize(args.run), indent=2))
