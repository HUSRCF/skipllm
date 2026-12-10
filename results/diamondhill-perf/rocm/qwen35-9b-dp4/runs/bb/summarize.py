"""Check the 4096 Writer side-stream timings and post-DDP gradients."""

import importlib.util
import json
from pathlib import Path


def read(path):
    return json.loads(path.read_text())


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def main():
    root = Path(__file__).resolve().parent
    assert (root / "overall-overlap").read_text().strip() == "0"
    reader = load_module("reader", root.parent / "ao/summarize.py")
    phase = load_module("phase", root.parent / "ar/summarize.py")
    candidate, actual = reader.load_arm(root, "overlap", 0, verify_writer=False)
    reference, expected = reader.load_arm(root, "reference", 0, verify_writer=False)
    prior, previous = reader.load_arm(root.parent / "az", "reference", 0, verify_writer=False)
    assert previous == expected
    assert actual["config"].pop("writer_overlap") == "math-and-first-replay"
    assert actual["config"] == expected["config"]
    for key in ("input_tokens", "supervised_tokens"):
        assert actual["workload_and_weights"][key] == expected["workload_and_weights"][key]
    ranks = range(actual["config"]["world"])
    counts = [read(root / "overlap" / f"benchmark-writer-overlap-rank-{rank}.json") for rank in ranks]
    assert all(row["calls"] == 6 * 17 * 48 and row["graphs"] == 6 * 17 and row["parameters"] == 48
               and row["queue_depth"] == 4 for row in counts)
    audits = {}
    for arm, data in (("overlap", candidate), ("reference", reference)):
        grads = [read(root / arm / f"benchmark-writer-gradient-rank-{rank}.json") for rank in ranks]
        assert all(grad["tensors"] == 48 and grad["gradient_bytes"] == 48 * 4096 * 12288 * 2 for grad in grads)
        assert grads.count(grads[0]) == len(grads), f"Writer all-reduce diverged across ranks for {arm}"
        audits[arm] = grads[0]
        data["median_stage_ms"] = phase.stage_times(root / arm, len(ranks), range(3, 7))
    summary = dict(
        calls_per_rank=counts,
        post_allreduce_writer_gradient=audits,
        equal_post_allreduce_writer_gradients=audits["overlap"] == audits["reference"],
        equality={key: actual[key] == expected[key] for key in expected},
        candidate=candidate, reference=reference, previous_reference=prior,
        speed_vs_reference=reference["benchmark"]["seconds"] / candidate["benchmark"]["seconds"],
        speed_vs_previous=prior["benchmark"]["seconds"] / candidate["benchmark"]["seconds"],
    )
    (root / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
