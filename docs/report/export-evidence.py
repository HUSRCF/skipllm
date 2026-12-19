"""Archive aggregate SkipLLM results and validate the published evidence ledger."""

import argparse
from datetime import datetime, timezone
from hashlib import sha256
import json
from pathlib import Path
import subprocess


REPORT = Path(__file__).resolve().parent
ROOT = REPORT.parents[1]
OUT = REPORT / "evidence"

WEB = "results/native-reader/web250m/evaluation"
V3 = "results/qwen35-v3-priority1-audit"
V4 = "results/qwen35-4b-v4-scalemax-20261205"
V4_EVAL = f"{V4}/evaluation-dual-track"
MULTI = "results/qwen35-4b-multiskip-v4-20261206"
MULTI_EVAL = f"{MULTI}/evaluation-internal"
NINE = "results/qwen35-9b-stage2-eval-20261209"
SEAM = "results/qwen35-9b-seam-pair-20261207"
PAIR = "results/qwen35-9b-stage2-pair-20261208"
DATA = "results/qwen35-9b-sft-ready-code-final-20261208"
MULTI_9B = "results/qwen35-9b-multiskip-20261210"
NINE_V2 = "results/qwen35-9b-v2-20261212"

SOURCES = {
    "web250m-fineweb": f"{WEB}/fineweb-heldout.json",
    "web250m-budget-audit": f"{WEB}/fineweb-teacher-forced-budget-audit.json",
    "web250m-4090": f"{WEB}/timing-4090-heldout.json",
    "web250m-lambada": f"{WEB}/lambada.json",
    "web250m-arc-easy": f"{WEB}/arc-easy.json",
    "web250m-piqa": f"{WEB}/piqa.json",
    "web250m-strict-cutoff": f"{WEB}/downstream-threshold-audit/equal_26_layers.json",
    "web250m-full36": f"{WEB}/downstream-threshold-audit/full36.json",
    "web250m-pair-plan": "results/native-reader/web250m/pair-plan.json",
    "native-reader-initial": "results/native-reader/report.json",
    "native-reader-pointer-trace": "results/native-reader/pointer-trace/report.json",
    "gemma-e4b-branches": "results/gemma-e4b-pilot/components/report.json",
    "qwen08b-retrofit-1b": "results/qwen35-08b-retrofit/reader-pilot-mi250/scale-1b/evaluation/paired-evaluation.json",
    "v2-pilot-default-cap180": "results/qwen35-math-cot-pilot/qwen35-9b/sample4/pilot-report.json",
    "v2-pilot-compact-cap180": "results/qwen35-math-cot-pilot/diagnostics-9b/compact_cap180_sample4/pilot-report.json",
    "v2-rollout": "results/qwen35-math-cot-v2-rollout/train/sample4/rollout-report.json",
    "v2-split": "results/qwen35-math-cot-v2-sft/splits/sft-split-plan.json",
    "v2-retrofit-pilot": "results/qwen35-math-cot-v2-eval/pilot-acceptance-report.json",
    "v2-native-parity": "results/qwen35-native-skip/parity-16seq.json",
    "v2-native-timing": "results/qwen35-native-skip/eval-pilot/timing-4090-batch1.json",
    "v2-seam-study": "results/qwen35-08b-finemath-preadapt/scheme-3a-summary.json",
    "v3-test-original": "results/qwen35-v3-registered-v2-final-test/test-overview.json",
    "v3-test-unified": f"{V3}/rescore-test-8arms.json",
    "v3-roles": f"{V3}/token-roles-reaudit.json",
    "v3-replay-audit": f"{V3}/replay-bank-decontamination-audit.json",
    "v3-training-sources": f"{V3}/training-source-composition.json",
    "v3-08b-timing": "results/qwen35-08b-v3-endgame/eval-pilot/timing-4090-batch1.json",
    "v3-4b-timing": "results/qwen35-4b-v3-seam-20261204t055845z/eval-pilot/timing-4090-batch1-four-arm.json",
    "v3-stage1-timing-160": "results/qwen35-v3-tonight-pipeline/stage1-timing-pareto/stage1-timing-summary.json",
    "v3-routing-controls": "results/qwen35-v3-tonight-pipeline/stage2-mechanisms-public-bench/stage2-routing-falsification-5arm.json",
    "v3-4b-onpolicy": "results/qwen35-4b-onpolicy-rollout/funnel-summary.json",
    "v4-training-split": f"{V4}/audited-split/sft-split-plan.json",
    "v4-training-complete": f"{V4}/training-complete.json",
    "v4-locked-recipe": f"{V4_EVAL}/locked-recipe.json",
    "v4-evaluation-complete": f"{V4_EVAL}/evaluation-complete.json",
    "v4-kl-ablation": f"{V4_EVAL}/internal-kl-ablation/summary.json",
    "v4-competition": "results/qwen35-4b-v4-post-eval-companion/v4-competition-and-truncation-report.json",
    "v4-math500-timing": "results/qwen35-4b-v4-post-eval-companion/v4-math500-nonoverlap-162-timing-batch1.json",
    "rebuilt-math-split": "results/qwen35-v3-tonight-pipeline/stage3-p0-and-v4-stream/v4-rebuilt-template-aware/sft-split-plan.json",
    "multigear-training-complete": f"{MULTI}/training-complete.json",
    "multigear-parity": f"{MULTI}/production-cache-parity.json",
    "multigear-lock": f"{MULTI}/locked-tau-star.json",
    "multigear-internal-accuracy": f"{MULTI_EVAL}/generation-summary.json",
    "multigear-wall-time": f"{MULTI_EVAL}/timing/timing-4090-batch1.json",
    "multigear-timing-ci": f"{MULTI_EVAL}/timing-confidence.json",
    "multigear-forced24-repeat": f"{MULTI_EVAL}/timing-forced24/paired-summary.json",
    "multigear-public-preflight": f"{MULTI_EVAL}/public-dp-preflight.json",
    "multigear-public-smoke": f"{MULTI_EVAL}/public-dp-smoke-mi250.json",
    "9b-science-collection": "results/qwen35-webinstruct-science/expansion-v1/rollout-30k/complete.json",
    "9b-code-collection": f"{DATA}/collection-report.json",
    "9b-data-split": f"{DATA}/split/sft-split-plan.json",
    "9b-data-tokenized": f"{DATA}/diamondhill-sft-data-manifest.json",
    "9b-stage1-plan": f"{SEAM}/plan.json",
    "9b-stage1-dynamic": f"{SEAM}/dynamic/done.json",
    "9b-stage1-static": f"{SEAM}/static/done.json",
    "9b-stage2-plan": f"{PAIR}/plan.json",
    "9b-stage2-dynamic-design": f"{NINE}/checkpoints/dynamic/design.json",
    "9b-stage2-static24-design": f"{NINE}/checkpoints/static24/design.json",
    "9b-stage2-dynamic": f"{NINE}/checkpoints/dynamic/done.json",
    "9b-stage2-static24": f"{NINE}/checkpoints/static24/done.json",
    "9b-evaluation-plan": f"{NINE}/experiment-plan.json",
    "9b-threshold": f"{NINE}/locked-tau-star-9b.json",
    "9b-timing-plan": f"{NINE}/timing-plan.json",
    "9b-batch-probe": f"{NINE}/batch-memory-probe.json",
    "9b-cross-device-parity": f"{NINE}/diamondhill-offload/parity.json",
    "9b-offload-assignment": f"{NINE}/diamondhill-offload/assignments.json",
    "9b-mi250-long-sequence-gate": "results/diamondhill-perf/rocm/qwen35-9b-dp4/runs/bl/summary.json",
    "9b-mi250-fused-sft-repeat": "results/diamondhill-perf/rocm/qwen35-9b-dp4/runs/bm/summary.json",
    "9b-mi250-replay-events": "results/diamondhill-perf/rocm/qwen35-9b-dp4/runs/bn/event-profile/events/replay-operator-events.json",
    "9b-mi250-checkpoint-io": "results/diamondhill-perf/rocm/qwen35-9b-dp4/runs/bo/production/production-p4501.json",
    "mi250-4090-paired-throughput": "results/diamondhill-perf/paired-throughput.json",
    "mi250-4090-fineweb-matched": "results/diamondhill-perf/rocm/parity-ffn-deferred-weight/training/reader-kv/vocab-deferred-weight-matched-hip2.json",
    "mi250-4090-qwen08b-b8": "results/diamondhill-perf/4090/qwen-b8-fla-conv-repeat.json",
}

PUBLISHED_9B = {
    "9b-stage2-native32-design": f"{NINE}/checkpoints/native32/design.json",
    "9b-stage2-native32": f"{NINE}/checkpoints/native32/done.json",
    "9b-math-three-arm-paired": f"{NINE}/paired-math-primary-three-arms.json",
    "9b-math-native32-paired": f"{NINE}/paired-math-primary-native32.json",
    "9b-math-level-length-decay": f"{NINE}/math-level-length-decay.json",
    "9b-timing-4090-batch1": f"{NINE}/timing-4090-batch1.json",
    "cap1024-followup": "results/qwen35-math-cap1024-20261210/complete.json",
    "v4-native32-cap1024": "results/qwen35-4b-native32-cap1024-20261210/complete.json",
    "cap1024-paired-seven-arms": "results/qwen35-math-cap1024-20261210/paired-seven-arms.json",
    "9b-multigear-complete": f"{MULTI_9B}/complete.json",
    "9b-multigear-parity": f"{MULTI_9B}/cache-parity.json",
    "9b-multigear-design": f"{MULTI_9B}/four-gear/design.json",
    "9b-multigear-done": f"{MULTI_9B}/four-gear/done.json",
    "9b-multigear-lock": f"{MULTI_9B}/evaluation/locked-tau-star-9b-four-gear.json",
    "9b-multigear-timing": f"{MULTI_9B}/evaluation/timing-4090-batch1.json",
    "multigear-public-supplement": f"{NINE_V2}/supplement-summary.json",
    "9b-frontier-timings": f"{NINE_V2}/timing/timings.json",
    "9b-v2-preflight-smoke": f"{NINE_V2}/preflight/paired-smoke-summary.json",
    "9b-v2-gsm1k-seal": f"{NINE_V2}/gsm1k/plan.json",
    "9b-v2-design": f"{NINE_V2}/evaluation-v2/checkpoint/design.json",
    "9b-v2-done": f"{NINE_V2}/evaluation-v2/checkpoint/done.json",
    "9b-v2-data-manifest": f"{NINE_V2}/evaluation-v2/checkpoint/sft-data-manifest.json",
    "9b-v2-native32-done": f"{NINE_V2}/evaluation-v2-controls/checkpoints/native32/done.json",
    "9b-v2-native32-primary": f"{NINE_V2}/evaluation-v2-controls/native32-primary-complete.json",
    "9b-v2-depth-comparison": f"{NINE_V2}/depth-comparison.json",
    "9b-v2-depth-paired-4337": f"{NINE_V2}/depth-observed-paired-4337.json",
    "9b-v2-training-ema": f"{NINE_V2}/depth-training-ema.json",
    "9b-v2-gpqa-diagnosis": f"{NINE_V2}/gpqa-diagnosis/summary.json",
    "9b-v2-gpqa-cap1024-letter": f"{NINE_V2}/gpqa-diagnosis/cap-format-20261214/summary.json",
    "9b-v2-recipe-audit-paired": f"{NINE_V2}/recipe-audit-20261214/paired.json",
    "9b-v2-middle-quota-paired": f"{NINE_V2}/ablation-20261214/middle-quota/paired.json",
    "9b-v2-bell-quota-paired": f"{NINE_V2}/ablation-20261214/bell-quota/paired.json",
    "9b-v2-epoch1-online-paired": f"{NINE_V2}/ablation-20261214/epoch-one/four-gear-online-paired.json",
    "9b-v2-epoch1-full-paired": f"{NINE_V2}/ablation-20261214/epoch-one/four-gear-full-paired.json",
    "9b-v2-epoch2-online-paired": f"{NINE_V2}/ablation-20261214/epoch-final/four-gear-online-paired.json",
    "9b-v2-epoch2-full-paired": f"{NINE_V2}/ablation-20261214/epoch-final/four-gear-full-paired.json",
    "9b-v2-cross-epoch-paired": f"{NINE_V2}/ablation-20261214/p4-main-20261216/progress-20261216/paired.json",
    "9b-v2-static24-done": f"{NINE_V2}/ablation-20261214/p4-main-20261216/progress-20261216/registered-optimized/static24/done.json",
    "9b-v2-tail1-done": f"{NINE_V2}/ablation-20261214/p4-main-20261216/progress-20261216/ablation-20261214/train-dp4-tail1/done.json",
    "9b-v2-short-done": f"{NINE_V2}/ablation-20261214/p4-main-20261216/progress-20261216/ablation-20261214/train-dp4-short/done.json",
    "9b-v2-branch-l13-20-plan": f"{NINE_V2}/ablation-20261214/branch-l13-20-20261215/formal-plan.json",
    "9b-v2-branch-l13-20-seam": f"{NINE_V2}/ablation-20261214/branch-l13-20-20261215/readings/seam-comparison.json",
    "9b-v2-branch-l13-20-align800": f"{NINE_V2}/ablation-20261214/branch-l13-20-20261215/readings/align-comparison.json",
    "9b-v2-branch-l13-20-complete": f"{NINE_V2}/ablation-20261214/branch-l13-20-20261215/readings/complete.json",
    "9b-v2-p1-p4-plan": f"{NINE_V2}/ablation-20261214/development/plan.json",
    "9b-v2-p4-screened-manifest": f"{NINE_V2}/ablation-20261214/development/p4-rocm-20261215/screened-manifest.json",
    "9b-v2-p4-amd-qwen-done": f"{NINE_V2}/ablation-20261214/development/p4-amd-20261215/done.json",
    "9b-v2-p4-glm-audit-done": f"{NINE_V2}/ablation-20261214/development/p4-glm-amd-20261216/done.json",
    "9b-v2-p4-glm-consensus": f"{NINE_V2}/ablation-20261214/p4-main-20261216/glm-review/summary.json",
    "9b-v2-p4-patch-manifest": f"{NINE_V2}/ablation-20261214/p4-main-20261216/patch.json",
    "9b-v2-p4-schedule-check": f"{NINE_V2}/ablation-20261214/p4-main-20261216/receipts/schedule-check.json",
}

ABLATIONS = f"{NINE_V2}/ablation-20261214"
SCIMCQ = f"{ABLATIONS}/p4-scimcq-20261217"
BILINGUAL = f"{ABLATIONS}/p4-bilingual-20261218"
EXTERNAL = "results/qwen35-v3-external-baselines-20261218"

# Publish completed comparisons separately from in-flight training and decode queues.
RECENT = {
    **{f"v3-hardtrunc18-{name}": f"{EXTERNAL}/hardtrunc18-audit-1219/{name}.json"
       for name in ("paired", "training", "pilot", "sensitivity", "observed-depth", "sources")},
    "v3-randomdepth-recovery": f"{EXTERNAL}/router-restart-1219/verified.json",
    "v3-randomdepth-test": f"{EXTERNAL}/08b/eval-test/randdepth15_24-random/summary.json",
    "v3-randomdepth-pilot": f"{EXTERNAL}/08b/eval-pilot/randdepth15_24-random/summary.json",
    "9b-p2-matched": f"{ABLATIONS}/p2-tail-control-20261216/readings/align-comparison.json",
    "9b-p4-depth": f"{ABLATIONS}/p4-main-20261216/eval-p4-20261216/followup/accuracy-depth.json",
    "9b-scimcq-schedule": f"{SCIMCQ}/readings/schedule-check.json",
    "9b-bilingual-schedule": f"{BILINGUAL}/readings/schedule-check.json",
    **{f"9b-{project}-{stage}": f"{path}/evaluation/{stage}/paired.json"
       for project, path in (("scimcq", SCIMCQ), ("bilingual", BILINGUAL))
       for stage in ("1995", "3990", "bell")},
    "9b-scimcq-selection": f"{ABLATIONS}/scimcq-controls-20261219/selection.json",
    "9b-scimcq-graph": f"{BILINGUAL}/timing-a/complete.json",
    "9b-scimcq-timing-ratios": f"{BILINGUAL}/timing-a/timing-ratios.json",
    "9b-length-diagnostic": f"{ABLATIONS}/ac-cap1024-20261219/decomposition.json",
}

PANELS = {"evalplus": 542, "science": 778, "math-primary": 4337, "math-canonical-extra": 3376}
ARMS = ("static24", "dynamic-online", "dynamic-full", "native32")

# The archive retains per-panel aggregates and paired statistics. Individual
# prompt IDs, token traces, device UUIDs, and raw trials stay in the run store.
OMIT_FIELDS = {
    "uuid", "gpu_uuid", "pci_bdf", "ppin", "boot_id", "current_boot_id", "pid",
    "paired_cases", "per_problem_trials", "per_problem", "records", "raw_rows", "rows_by_id",
    "question_ids", "prompt_ids", "token_ids", "output_ids", "examples", "failure_examples",
    "items", "details", "long_tail_records", "threshold_trials", "active",
}
PATH_ROOTS = {
    "/data/zhuoxu/hipfire/skipllm/": "",
    "/media/PM4500/skipllm/": "$DIAMONDHILL_REPO/",
    "/media/P4501/skipllm-runs/": "$DIAMONDHILL_RUNS/",
    "/data/zhuoxu/datasets/": "$DATASETS/",
}


def exported(value):
    if isinstance(value, dict):
        return {exported(k): exported(v) for k, v in value.items() if k not in OMIT_FIELDS
                and not (k == "rows" and isinstance(v, list))}
    if isinstance(value, list):
        return [exported(v) for v in value]
    if isinstance(value, str):
        for prefix, alias in PATH_ROOTS.items():
            value = value.replace(prefix, alias)
    return value


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + "\n")


def local_progress():
    current = {}
    for arm in ARMS:
        root = ROOT / NINE / "arms" / arm
        progress = root / "progress.json"
        grids = {}
        completed = set()
        for panel, size in PANELS.items():
            dirs = (root / "decode" / panel / arm).glob("shard-*")
            rows, mi250_rows, r9700_rows, finished = 0, 0, 0, 0
            for d in dirs:
                raw = d / "raw.jsonl"
                full = raw.is_file()
                source = raw if full else d / "in-progress.jsonl"
                try:
                    count = source.read_bytes().count(b"\n")
                except FileNotFoundError:
                    continue
                rows += count
                finished += int(full)
                if full:
                    completed.add((panel, d.name.split("-")[1]))
                    mi250 = any((d / receipt).is_file() for receipt in ("diamondhill.json", "diamondhill-stack.json"))
                    r9700 = (d / "x570.json").is_file()
                    if mi250 and r9700:
                        raise ValueError(f"Conflicting device receipts in {d}")
                    mi250_rows += mi250 * count
                    r9700_rows += r9700 * count
            summary = root / "decode" / panel / "summary.json"
            grids[panel] = {"questions": size, "rows_written": rows, "completed_raw_shards": finished,
                            "imported_mi250_rows": mi250_rows, "imported_r9700_rows": r9700_rows,
                            "score_published": summary.is_file()}
        p = json.loads(progress.read_text()) if progress.is_file() else {}
        failed = [entry for entry in p.get("failed", [])
                  if (entry["task"][0], str(entry["task"][2])) not in completed]
        current[arm] = {"controller_seen": progress.is_file(), "updated_utc": p.get("updated_utc"),
                        "failed_shards": len(failed), "panels": grids}
    return current


def refresh(remote_status):
    OUT.mkdir(parents=True, exist_ok=True)
    sources = {**SOURCES, **RECENT}
    for name, path in PUBLISHED_9B.items():
        if (ROOT / path).is_file():
            sources[name] = path
    for panel in PANELS:
        sources[f"9b-baseline-{panel}"] = f"results/qwen35-9b-baseline-eval-20261208/decode/{panel}/summary.json"
        for arm in ARMS:
            p = f"{NINE}/arms/{arm}/decode/{panel}/summary.json"
            if (ROOT / p).is_file():
                sources[f"9b-{arm}-{panel}"] = p
        for mode in ("online", "full"):
            arm = f"four-gear-{mode}"
            p1 = f"{MULTI_9B}/evaluation/arms/{arm}/decode/{panel}/summary.json"
            if (ROOT / p1).is_file():
                sources[f"9b-multigear-{mode}-{panel}"] = p1
            p2 = f"{NINE_V2}/evaluation-v2/arms/{arm}/decode/{panel}/summary.json"
            if (ROOT / p2).is_file():
                sources[f"9b-v2-{mode}-{panel}"] = p2
            p2_pair = f"{NINE_V2}/evaluation-v2/arms/{arm}/decode/{panel}/paired-vs-v1.json"
            if (ROOT / p2_pair).is_file():
                sources[f"9b-v2-{mode}-paired-{panel}"] = p2_pair
    missing = [path for path in sources.values() if not (ROOT / path).is_file()]
    if missing:
        raise FileNotFoundError("\n".join(missing))

    entries = {}
    for name, rel in sources.items():
        raw = (ROOT / rel).read_bytes()
        data = json.loads(raw)
        write_json(OUT / f"{name}.json", exported(data))
        entries[f"{name}.json"] = {"run_store_path": rel, "source_sha256": sha256(raw).hexdigest()}

    snapshot = datetime.now(timezone.utc).isoformat(timespec="seconds")
    write_json(OUT / "9b-progress-snapshot.json", {
        "observed_at_utc": snapshot, "panels_per_arm": PANELS, "arms": local_progress(),
        "diamondhill": exported(json.loads(remote_status.read_text())) if remote_status else None,
        "final_batch1_timing_published": (ROOT / NINE / "timing-4090-batch1.json").is_file(),
    })
    entries["9b-progress-snapshot.json"] = {"run_store_path": f"{NINE}/arms", "observed_at_utc": snapshot}
    for name, entry in entries.items():
        entry["archive_sha256"] = sha256((OUT / name).read_bytes()).hexdigest()
    write_json(OUT / "manifest.json", {
        "revision_before_report": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
        "observed_at_utc": snapshot, "entries": entries,
    })


def check():
    entries = json.loads((OUT / "manifest.json").read_text())["entries"]
    present = {p.name for p in OUT.glob("*.json")} - {"manifest.json"}
    if present != entries.keys():
        raise ValueError(f"Manifest and evidence directory differ: {present ^ entries.keys()}")
    for name, entry in entries.items():
        raw = (OUT / name).read_bytes()
        if sha256(raw).hexdigest() != entry["archive_sha256"]:
            raise ValueError(f"Archive checksum mismatch for {name}")
        json.loads(raw)
    print(f"Verified {len(entries)} archived evidence files")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--remote-status", type=Path)
    cli = parser.parse_args()
    if not cli.check:
        refresh(cli.remote_status)
    check()
