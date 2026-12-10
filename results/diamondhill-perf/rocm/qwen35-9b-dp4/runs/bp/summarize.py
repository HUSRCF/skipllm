"""Validate intact recovery checkpoints and the continuing DP4 training state."""

import json
from pathlib import Path


def read(path):
    return json.loads(path.read_text())


def checkpoint_timings(path):
    writer = None
    timings = {}
    for line in path.read_text().splitlines():
        if line.startswith("checkpoint writer: "):
            writer = line.split()[-1]
        if line.startswith('{"checkpoint_step":'):
            row = json.loads(line)
            assert writer in ("overlapped", "serial") and writer not in timings
            assert row["checkpoint_step"] == 3
            assert abs(row["checkpoint_save_seconds"] - sum(row[key] for key in (
                "serialize_seconds", "readback_seconds", "publish_seconds",
            ))) < 2.0
            timings[writer] = row
    assert list(timings) == ["overlapped", "serial"]
    return timings


def actual_states(folder):
    curve = [json.loads(line) for line in (folder / "curve.jsonl").read_text().splitlines()]
    assert [row["step"] for row in curve] == list(range(1, 6))
    finished = read(folder / "done.json")
    assert finished["total_steps"] == 5
    assert finished["final_subval"] == read(folder / "subval-step-5.json")
    return dict(
        curves=[{key: value for key, value in row.items() if key not in ("wall_sec", "memory_gib")} for row in curve],
        design=read(folder / "design.json"),
        validation=[read(folder / f"subval-step-{step}.json") for step in (0, 5)],
        done={key: value for key, value in finished.items() if key != "wall_seconds"},
        end_states=[read(folder / f"end-state-rank-{rank}.json") for rank in range(4)],
    )


def main():
    root = Path(__file__).resolve().parent
    assert (root / "overall-recovery").read_text().strip() == "0"
    assert "Resuming at step 4/5" in (root / "resumed.log").read_text()
    timings = checkpoint_timings(root / "uninterrupted.log")
    bytes_on_disk = read(root / "checkpoint-inventory-bytes.json")
    manifests = {}
    states = {"overlapped": root / "overlap", "serial": root / "serial"}
    for writer, directory in states.items():
        manifest = read(directory / "resume/latest.json")
        assert manifest["generation"] == "step-000003" and manifest["progress"]["step"] == 3
        files = timings[writer]["files"]
        assert manifest["sha256"] == {name: stat["sha256"] for name, stat in files.items()}
        assert bytes_on_disk[writer] == {name: stat["bytes"] for name, stat in files.items()}
        assert all(stat["write_seconds"] > 0 and stat["readback_seconds"] > 0 for stat in files.values())
        manifests[writer] = manifest
    expected = actual_states(root / "uninterrupted")
    actual = actual_states(root / "overlap")
    assert actual["design"]["context"] == 4096 and actual["design"]["fused_9b_sft"]
    final = actual["end_states"]
    assert final[0]["model"]["bytes"] == 17_924_391_938
    assert sum(row["optimizer"]["bytes"] for row in final) > 107_000_000_000
    total_bytes = sum(bytes_on_disk["overlapped"].values())
    assert total_bytes > 125_000_000_000
    delta = {key: timings["serial"][key] - timings["overlapped"][key] for key in (
        "serialize_seconds", "readback_seconds", "checkpoint_save_seconds",
    )}
    equality = {key: expected[key] == actual[key] for key in expected}
    equality["pair_has_identical_files"] = manifests["serial"] == manifests["overlapped"]
    summary = dict(checkpoint_bytes=total_bytes, timings=timings, seconds_saved=delta, equality=equality,
                   final_model=final[0]["model"], final_optimizer=[row["optimizer"] for row in final],
                   save_ratio=timings["serial"]["checkpoint_save_seconds"] / timings["overlapped"]["checkpoint_save_seconds"])
    (root / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    assert all(equality.values()), equality


if __name__ == "__main__":
    main()
