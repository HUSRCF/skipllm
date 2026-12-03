"""Collect the single-GCD Qwen timing, target parity, and FLA operator results."""

import json
import statistics
from pathlib import Path


ROOT = Path(__file__).resolve().parent


def read(name):
    return json.loads((ROOT / name).read_text())


def timing(name, hip=0):
    result = read(f"{name}-hip{hip}.json")
    rank, = result["ranks"]
    return {
        "tokens_per_second": result["tokens_per_second"], "ms_per_step": result["ms_per_step"],
        "timed_updates": result["steps"], "tokens_per_update": result["effective_tokens_per_step"],
        "peak_reserved_gib": result["max_reserved_gib"],
        "first_update": rank["first_update"], "final_loss": rank["loss"],
        "final_deep_ce": rank["deep_ce"], "state_sha256": rank["state_sha256"],
        "matched_gradient_check": rank["parity"], "microbatch_parity": rank.get("microbatch_parity"),
        "dev": rank.get("dev"),
    }


def paired_timings(control_name, variant_name, hip):
    baseline, candidate = (timing(name, hip) for name in (control_name, variant_name))
    assert (baseline["timed_updates"], baseline["tokens_per_update"]) == (
        candidate["timed_updates"], candidate["tokens_per_update"])
    return {
        "hip": hip, "baseline": baseline, "candidate": candidate,
        "relative_throughput_pct": 100 * (candidate["tokens_per_second"] / baseline["tokens_per_second"] - 1),
        "matches_first_update": baseline["first_update"] == candidate["first_update"],
        "matches_all_state": baseline["state_sha256"] == candidate["state_sha256"],
        "dev_deltas": {name: value - baseline["dev"][name] for name, value in candidate["dev"].items()},
    }


def profiled_update(name, hip=0):
    result = read(f"{name}-hip{hip}.json")
    profile = {row["operator"]: row for row in result["ranks"][0]["profile"]}
    keys = ("aten::mm", "aten::topk", "ChunkGatedDeltaRuleFunction",
            "ChunkGatedDeltaRuleFunctionBackward", "aten::_fused_adamw_",
            "aten::_flash_attention_backward", "diamondhill_probe::grouped_kl_backward")
    return {"tokens_per_second": result["tokens_per_second"],
            "operators": {key: profile[key] for key in keys if key in profile}}


def teacher_target_summary(probes):
    by_mode = {}
    for batch in probes["batches"]:
        for row in batch["measurements"]:
            by_mode.setdefault(row["mode"], []).append(row)
    return {
        mode: {"median_ms": statistics.median(r["microseconds"] / 1000 for r in rows),
               "rows_matching_ordered_topk": sum(r["ordered_topk_exact_rows"] for r in rows),
               "max_logprob_delta": max(r["max_same_order_logprob_delta"] for r in rows),
               "max_ce_delta": max(r["max_ce_delta"] for r in rows)}
        for mode, rows in by_mode.items()
    }


def main():
    profile = read("profile-hip0.json")
    kernels = {row["operator"]: row["self_gpu_ms"] for row in profile["ranks"][0]["profile"]}
    operations = {key: kernels[key] for key in ("aten::mm", "aten::topk", "ChunkGatedDeltaRuleFunction",
                                                "ChunkGatedDeltaRuleFunctionBackward", "aten::_fused_adamw_")}
    output = {"profile": {"tokens_per_second": profile["tokens_per_second"], "profile_gpu_ms": operations}}
    runs = {name: timing(name) for name in ("control-a", "control-b", "bf16-topk", "sparse-train", "bf16-topk-repeat",
                                            "retain-train", "retain-train-sparse")
            if (ROOT / f"{name}-hip0.json").is_file()}
    if {"control-a", "control-b", "bf16-topk"} <= runs.keys():
        controls = (runs["control-a"], runs["control-b"])
        baseline_tps = statistics.mean(row["tokens_per_second"] for row in controls)
        bf16 = runs["bf16-topk"]
        output["bf16_teacher_topk"] = {"relative_throughput_pct": (bf16["tokens_per_second"] / baseline_tps - 1) * 100,
                                      "matches_all_state": all(row["state_sha256"] == bf16["state_sha256"]
                                                               for row in controls),
                                      "matches_first_update": all(row["first_update"] == bf16["first_update"]
                                                                  for row in controls)}
    if {"sparse-train", "bf16-topk", "bf16-topk-repeat"} <= runs.keys():
        baseline_tps = statistics.mean(runs[name]["tokens_per_second"] for name in ("bf16-topk", "bf16-topk-repeat"))
        output["sparse_student_gradient"] = {
            "relative_throughput_pct": (runs["sparse-train"]["tokens_per_second"] / baseline_tps - 1) * 100,
            "matches_all_state": runs["sparse-train"]["state_sha256"] == runs["bf16-topk"]["state_sha256"],
        }
    for base, candidate in (("bf16-topk", "retain-train"), ("sparse-train", "retain-train-sparse")):
        if {base, candidate} <= runs.keys():
            output[candidate] = {
                "relative_throughput_pct": (runs[candidate]["tokens_per_second"] / runs[base]["tokens_per_second"] - 1) * 100,
                "matches_all_state": runs[candidate]["state_sha256"] == runs[base]["state_sha256"],
            }
    long_names = ("bf16-topk-long", "sparse-train-long")
    if all((ROOT / f"{name}-hip4.json").is_file() for name in long_names):
        baseline, candidate = (timing(name, hip=4) for name in long_names)
        output["full_endpoint"] = {
            "baseline": baseline, "candidate": candidate,
            "relative_throughput_pct": (candidate["tokens_per_second"] / baseline["tokens_per_second"] - 1) * 100,
            "dev_deltas": {name: value - baseline["dev"][name] for name, value in candidate["dev"].items()},
        }
    probes = read("teacher-topk-hip4.json")
    output["teacher_targets"] = teacher_target_summary(probes)
    output["teacher_topk_stress_ties_match"] = probes["stress_ties_bitwise_equal"]
    if (ROOT / "guarded-topk-hip2.json").is_file():
        guarded = read("guarded-topk-hip2.json")
        output["guarded_teacher_targets"] = {
            "measurements": teacher_target_summary(guarded), "near_saturation": guarded["near_saturation"],
        }
    for name, control, candidate, hip in (("joint_tail", "tail-control", "tail-joint", 0),
                                          ("guarded_teacher", "guarded-control", "guarded-teacher", 4),
                                          ("combined", "combined-control", "combined-variant", 4),
                                          ("guarded_teacher_128", "combined-control", "guarded-long", 4),
                                          ("joint_tail_128", "tail-long-control", "tail-long", 0),
                                          ("overlap_teacher", "overlap-control", "overlap-variant", 0),
                                          ("overlap_teacher_targets", "overlap-targets-control", "overlap-targets-variant", 4),
                                          ("guarded_teacher_overlap", "guard-overlap-control", "guard-overlap-variant", 0),
                                          ("larger_microbatch", "batch8-accum2", "batch16-grouped", 0),
                                          ("larger_microbatch_128", "batch8-long-control", "batch16-long-grouped", 4),
                                          ("microbatch_24", "batch8-accum3", "batch24-grouped", 6),
                                          ("microbatch_24_guarded_128", "batch24-long-baseline", "batch24-long-guarded", 0),
                                          ("microbatch_24_guarded_reverse", "batch24-reverse-baseline",
                                           "batch24-reverse-guarded", 0),
                                          ("microbatch_24_joint_tail", "batch24-tail-control",
                                           "batch24-joint-tail", 0),
                                          ("microbatch_24_wider_vocab", "batch24-vocab4096-r3",
                                           "batch24-vocab6144-r3", 0),
                                          ("microbatch_24_fla_schedule_train", "batch24-fla-reference",
                                           "batch24-fla-tuned", 4),
                                          ("microbatch_24_vocab_dx", "batch24-vocab6144-dx-control",
                                           "batch24-vocab6144-dx-tuned", 0),
                                          ("wide_vocabulary", "wide-vocab4096", "wide-vocab8192", 4)):
        if all((ROOT / f"{mode}-hip{hip}.json").is_file() for mode in (control, candidate)):
            output[name] = paired_timings(control, candidate, hip)
    for hip in (4, 6):
        names = ("batch24-teacher-topk-original", "batch24-teacher-topk-screened")
        if all((ROOT / f"{mode}-hip{hip}.json").is_file() for mode in names):
            log = (ROOT / f"batch24-screened-topk-pair-hip{hip}.log").read_text()
            assert "screened teacher batches: 216" in log
            output.setdefault("microbatch_24_screened_topk", {})[f"hip{hip}"] = paired_timings(*names, hip)
    for label in ("exact", "reverse"):
        names = (f"qwen-projections-{label}-reference", f"qwen-projections-{label}-tuned")
        for hip in (0, 4, 6):
            if all((ROOT / f"{mode}-hip{hip}.json").is_file() for mode in names):
                control, tuned = (read(f"{mode}-hip{hip}.json") for mode in names)
                for key in ("checkpoint_step", "batch", "chunk", "torch", "hip", "kernel", "route_objective"):
                    assert control[key] == tuned[key]
                assert control["tuning"].endswith("vocab6144-dx-trial.csv")
                assert tuned["tuning"] != control["tuning"]
                output.setdefault("qwen_projection_tuning", {})[f"{label}-hip{hip}"] = paired_timings(*names, hip)
    names = ("qwen-projections-micro16x2-tuned", "qwen-projections-micro32-tuned")
    if all((ROOT / f"{mode}-hip4.json").is_file() for mode in names):
        reference, larger = (read(f"{mode}-hip4.json") for mode in names)
        assert (reference["batch"], reference["accumulate"]) == (16, 2)
        assert (larger["batch"], larger["accumulate"]) == (32, 1)
        for key in ("checkpoint_step", "chunk", "tuning", "route_objective", "kernel"):
            assert reference[key] == larger[key]
        output["microbatch_32_tuned"] = paired_timings(*names, 4)
    eager_files = ("batch8-eager-dev-hip0.json", "batch16-eager-dev-hip4.json")
    if "larger_microbatch_128" in output and all((ROOT / name).is_file() for name in eager_files):
        eager = [read(name) for name in eager_files]
        assert all(row["eager_dev"] and row["dev_batch"] == 8 for row in eager)
        original = output["larger_microbatch_128"]
        control, candidate = (row["ranks"][0] for row in eager)
        output["larger_microbatch_eager_dev"] = {
            "inputs": eager_files,
            "baseline_state_matches_same_card_pair": control["state_sha256"] == original["baseline"]["state_sha256"],
            "candidate_state_matches_same_card_pair": candidate["state_sha256"] == original["candidate"]["state_sha256"],
            "baseline": control["dev"], "candidate": candidate["dev"],
            "deltas": {key: value - control["dev"][key] for key, value in candidate["dev"].items()},
        }
    for name in ("joint-tail", "guarded-teacher", "combined"):
        audit_name = f"audit-{name}-hip0.json"
        if (ROOT / audit_name).is_file():
            output.setdefault("isolated_training_audits", {})[name] = read(audit_name)["ranks"][0]["parity"]
    profile_names = ("batch8-profile", "batch16-profile")
    if all((ROOT / f"{name}-hip0.json").is_file() for name in profile_names):
        output["larger_microbatch_profile"] = {name: profiled_update(name) for name in profile_names}
    output["runs"] = runs
    if (ROOT / "native-smoke" / "verification.json").is_file():
        output["native_smoke"] = read("native-smoke/verification.json")
    if (ROOT / "sparse-kl-wide-hip4.json").is_file():
        output["wide_vocabulary_index_check"] = read("sparse-kl-wide-hip4.json")
    if (ROOT / "dense-gradient-layout-hip0.json").is_file():
        output["dense_gradient_layout"] = read("dense-gradient-layout-hip0.json")
    if (ROOT / "batch24-guarded-profile-hip0.json").is_file():
        output["microbatch_24_guarded_profile"] = profiled_update("batch24-guarded-profile")
    if (ROOT / "sparse-kl-12288-hip4.json").is_file():
        output["vocabulary_12288_index_check"] = read("sparse-kl-12288-hip4.json")
    profile_names = ("batch24-vocab4096-profile", "batch24-vocab6144-profile")
    if all((ROOT / f"{name}-hip6.json").is_file() for name in profile_names):
        output["microbatch_24_wider_vocab_profiles"] = {name: profiled_update(name, hip=6)
                                                       for name in profile_names}
    if (ROOT / "batch24-fla-schedule-hip4.json").is_file():
        output["microbatch_24_fla_schedule"] = read("batch24-fla-schedule-hip4.json")
    if (ROOT / "teacher-screened-ties-topk-hip4.json").is_file():
        output["teacher_screened_topk"] = read("teacher-screened-ties-topk-hip4.json")
    if (ROOT / "teacher-screened-native-hip0.json").is_file():
        output["teacher_screened_native_kernel"] = read("teacher-screened-native-hip0.json")
    if (ROOT / "native-screened-smoke-hip0" / "verification.json").is_file():
        output["teacher_screened_native_smoke"] = read("native-screened-smoke-hip0/verification.json")
    (ROOT / "summary.json").write_text(json.dumps(output, indent=2) + "\n")


if __name__ == "__main__":
    main()
