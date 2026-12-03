"""Verify the cached CoT smoke runs and summarize the paired training speeds."""

import json
from pathlib import Path


ROOT = Path(__file__).resolve().parent


def read(path):
    return json.loads((ROOT / path).read_text())


def summarize_run(name):
    design = read(f"{name}/design.json")
    done = read(f"{name}/done.json")
    rows = {row["step"]: row for row in
            map(json.loads, (ROOT / name / "curve.jsonl").read_text().splitlines())}
    assert design["teacher_cache"] == "qwen35-cached-top64-v1"
    assert design["normalization"] == "global-supervised-tokens"
    assert "teacher_ce" not in done["dev"]
    if design["arm"] == "dynamic":
        assert design["route_objective"] == "teacher-boundary"
        assert design["route_writer_grad"] and "route_spearman" in done["dev"]
    return design, done, rows


def pair(reference, candidate):
    ctrl_design, ctrl_done, ctrl = summarize_run(reference)
    new_design, new_done, new = summarize_run(candidate)
    for key in ("arm", "world", "batch", "accumulate", "init_weights", "data_manifest_sha256"):
        assert ctrl_design[key] == new_design[key]
    for key in ("step", "tokens", "supervised_tokens_since_start"):
        assert ctrl_done[key] == new_done[key]
    assert not ctrl_design.get("joint_vocab") and ctrl_design["chunk"] == 512
    assert new_design["joint_vocab"] and new_design["chunk"] == 1536
    end = ctrl_done["step"]
    warmup = 8

    def throughput(rows):
        window = rows[end]["wall"] - rows[warmup]["wall"]
        slots = rows[end]["tokens"] - rows[warmup]["tokens"]
        targets = rows[end]["supervised_tokens_since_start"] - rows[warmup]["supervised_tokens_since_start"]
        return {"context_tokens_per_second": slots / window, "supervised_tokens_per_second": targets / window,
                "peak_reserved_gib": rows[end]["memory_gib"], "supervised_tokens": targets}

    base, joined = throughput(ctrl), throughput(new)
    assert base["supervised_tokens"] == joined["supervised_tokens"]
    return {"reference": reference, "candidate": candidate, "warmup_steps": warmup, "timed_steps": end - warmup,
            "baseline": base, "joined": joined,
            "speedup_pct": 100 * (joined["supervised_tokens_per_second"] / base["supervised_tokens_per_second"] - 1),
            "initial_loss_delta": new[1]["loss"] - ctrl[1]["loss"]}


def main():
    result = {"gradient_audit": read("ddp.json")}
    for name in ("dynamic", "static18", "dynamic-dp2"):
        design, done, _ = summarize_run(name)
        result.setdefault("smoke_runs", {})[name] = {"world": design["world"], "updates": done["step"],
                                                     "supervised_tokens": done["supervised_tokens_since_start"],
                                                     "retained_route_metrics": "route_spearman" in done["dev"]}
    assert read("static18-done-step4.json")["step"] == 4
    assert result["smoke_runs"]["static18"]["updates"] == 6
    resume = read("resume-equivalence.json")
    assert all(resume[key] for key in ("model_equal", "optimizer_equal", "design_equal"))
    result["resume_equivalence"] = resume
    online = read("online-smoke/done.json")
    assert online["step"] == 1 and "teacher_ce" in online["dev"]
    result["online_smoke"] = {"steps": online["step"], "teacher_ce": online["dev"]["teacher_ce"]}
    result["timing_pairs"] = [pair(f"dynamic-512{suffix}", f"dynamic-joined{suffix}")
                              for suffix in ("", "-r2")
                              if (ROOT / f"dynamic-512{suffix}/done.json").is_file()
                              and (ROOT / f"dynamic-joined{suffix}/done.json").is_file()]
    (ROOT / "summary.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
