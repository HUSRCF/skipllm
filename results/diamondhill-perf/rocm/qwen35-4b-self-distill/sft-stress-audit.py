"""Validate the fixed Registered-v2 stress batches in a packed DP4 result."""

import argparse
from hashlib import sha256
import json
import math
from pathlib import Path
import tarfile


def rank_records(log):
    decoder = json.JSONDecoder()
    for line in log.splitlines():
        # torchrun can append a rank record immediately after a training step record.
        start = line.find('{"rank"')
        while start >= 0:
            row, end = decoder.raw_decode(line, start)
            yield row
            start = line.find('{"rank"', end)


def load_arm(archive, job, name, policy, out, *, graph_embedding=None, sparse_embedding=False, tail_mode=None,
             dp4_sync=False):
    writer_graph = graph_embedding is not None
    audit_update = writer_graph or sparse_embedding or tail_mode is not None or dp4_sync
    def read(file):
        return archive.extractfile(f"{job}/{file}").read()

    files = ("design.json", "benchmark.json", "curve.jsonl", "subval-step-0.json")
    raw = {file: read(f"{name}/{file}") for file in files}
    design = json.loads(raw["design.json"])
    steps = design["total_steps"]
    last = f"subval-step-{steps}.json"
    raw[last] = read(f"{name}/{last}")
    records = [json.loads(line) for line in raw["curve.jsonl"].splitlines()]
    stats = json.loads(raw["benchmark.json"])
    warmup = steps - stats["timed_steps"]
    if design["world"] != 4 or warmup != 2 or [r["step"] for r in records] != list(range(1, steps + 1)):
        raise ValueError(f"Incomplete stress schedule or timing window in {name}")
    schedule = None
    if not audit_update:
        raw["registered-schedule.json"] = read(f"{name}/registered-schedule.json")
        schedule = json.loads(raw["registered-schedule.json"])
        selected = schedule["selected"]
        replay_rows = design["context"] * design["fineweb_rows_per_step"]
        padded_positions = sum(row["padded_math_positions"] + replay_rows for row in selected[warmup:])
        if len(selected) != steps or padded_positions != stats["input_tokens"]:
            raise ValueError(f"Measured input positions differ from scheduled work in {name}")
    supervised = sum(records[-1][key] - records[warmup - 1][key]
                     for key in ("math_supervised_tokens", "fineweb_supervised_tokens"))
    if supervised != stats["supervised_tokens"]:
        raise ValueError(f"Measured supervised tokens differ from the curve in {name}")
    for field in ("input", "supervised"):
        rate = stats[f"{field}_tokens"] / stats["seconds"]
        if not math.isclose(rate, stats[f"{field}_tokens_per_second"], rel_tol=1e-10):
            raise ValueError(f"Invalid timed rate for {field} in {name}")

    cached = tail_mode is not None or policy in ("route-cache", "route-lookup", "route-graph", "route-embed",
                                                "route-deferred-math")
    if design.pop("cache_math_batches", False) != cached or design.pop("prefetch_route_width", False) != cached:
        raise ValueError(f"Unexpected data or routing flags in {name}")
    dispatch = list(rank_records(read(f"{name}.log").decode()))
    tails = sorted((r for r in dispatch if "online_tail_batches" in r), key=lambda r: r["rank"])
    if tail_mode is not None:
        if design.pop("online_tail_mode", "separate") != tail_mode:
            raise ValueError(f"The Tail mode differs from the experiment plan in {name}")
        if tail_mode == "separate":
            if tails:
                raise ValueError(f"The separate Tail control unexpectedly packed Tail batches in {name}")
        else:
            import numpy as np

            online_steps = max(0, steps - design["router_mask_warmup_steps"])
            expected_ranks = list(range(4))
            if [r["rank"] for r in tails] != expected_ranks:
                raise ValueError(f"Missing Tail dispatch counts in {name}")
            for row in tails:
                rng = np.random.default_rng([design["seed"], 1777, row["rank"]])
                online_math = int((rng.random(online_steps * design["math_micro_per_step"]) < .5).sum())
                expected = online_math + online_steps
                splits = 31 * expected if tail_mode == "split-projections" else 0
                if (row["online_tail_mode"] != tail_mode or row["online_tail_batches"] != expected
                        or row["online_tail_split_projections"] != splits):
                    raise ValueError(f"The Tail dispatches do not match the routed schedule in {name}: {row}")
    fla = sorted((row for row in dispatch if "retained_fla_source_sha256" in row), key=lambda r: r["rank"])
    if ([r["rank"] for r in fla] != list(range(4)) or not all(row["calls"] for row in fla)
            or any((r.get("lookup_swiglu_calls", 0) > 0) != (policy == "route-lookup") for r in fla)):
        raise ValueError(f"Missing FLA rank or invalid activation dispatch in {name}")
    first_update = []
    graphs = []
    if audit_update:
        for row in fla:
            update = row["first_update"]
            fields = {"optimizer_shard_sha256"}
            if row["rank"] == 0:
                fields.update(("gradients_sha256", "parameters_sha256"))
            if update.keys() != fields or not all(len(value) == 64 for value in update.values()):
                raise ValueError(f"Incomplete first ZeRO update audit in {name}")
            first_update.append(update)
            if "writer_graph" in row:
                graphs.append(row["writer_graph"])
        if policy == "route-graph":
            if len(graphs) != 4 or any(g["shape"] != [2, 192] or g["graph_dispatches"] <= 0
                                       or g["graph_bytes"] <= 0 or g["graph_setup_seconds"] <= 0
                                       or g.get("graph_includes_embedding", True) != graph_embedding for g in graphs):
                raise ValueError(f"Incomplete Writer graph dispatch evidence in {name}")
            if not any(g["guarded_gradient_copies"] > 0 for g in graphs):
                raise ValueError(f"No first-gradient protection was exercised in {name}")
        elif graphs:
            raise ValueError(f"Unexpected Writer graph dispatch in {name}")
    embedding_guards = [row.get("sparse_embedding") for row in fla]
    if policy == "route-embed":
        expected = steps * (design["math_micro_per_step"] + 1)
        if any(guard != dict(embedding_forwards=expected, embedding_joins=expected) for guard in embedding_guards):
            raise ValueError(f"Missing tied embedding gradient joins in {name}")
    elif any(guard is not None for guard in embedding_guards):
        raise ValueError(f"Unexpected sparse embedding gradient joins in {name}")
    sync = []
    if dp4_sync:
        want_forwards = dict(no_sync=steps * design["math_micro_per_step"], synchronized=steps)
        fields = ("gradients_sha256", "parameters_sha256", "optimizer_shard_sha256")
        for row in fla:
            state = row["dp4_sync"]
            if state["forwards"] != want_forwards or set(state["updates"]) != {"1", str(steps)}:
                raise ValueError(f"Unexpected synchronization schedule in {name} rank {row['rank']}")
            for update in state["updates"].values():
                if set(update) != set(fields) or not all(len(update[key]) == 64 for key in fields):
                    raise ValueError(f"Incomplete synchronized hashes in {name} rank {row['rank']}")
            deferred = state["deferred_math_projections"]
            if ((policy == "route-deferred-math" and deferred < want_forwards["no_sync"])
                    or (policy != "route-deferred-math" and deferred)):
                raise ValueError(f"Unexpected deferred projection count in {name} rank {row['rank']}")
            sync.append(dict(rank=row["rank"], **state))
    prefetches = sorted((r for r in dispatch if "prefetched_route_widths" in r), key=lambda r: r["rank"])
    cache = sorted((r for r in dispatch if "math_cache_bytes" in r), key=lambda r: r["rank"])
    if cached:
        if ([r["rank"] for r in prefetches] != list(range(4))
                or not all(r["prefetched_route_widths"] > 0 for r in prefetches)
                or [r["rank"] for r in cache] != list(range(4))
                or not all(r["math_cache_batches"] == steps * design["math_micro_per_step"]
                           and r["math_cache_bytes"] > 0 for r in cache)):
            raise ValueError(f"Missing route or cache evidence in {name}")
    elif cache or prefetches:
        raise ValueError(f"Unexpected cache dispatch in {name}")
    out.mkdir(parents=True, exist_ok=True)
    for filename, data in raw.items():
        (out / filename).write_bytes(data)
    (out / "dispatch.json").write_text(json.dumps(dispatch, indent=2) + "\n")
    fla_keys = ("rank", "retained_fla_source_sha256") if writer_graph or tail_mode is not None else tuple(
        key for key in fla[0] if key not in ("lookup_swiglu_calls", "first_update", "sparse_embedding", "writer_graph", "dp4_sync")
    )
    return dict(name=name, design=design, schedule=schedule, benchmark=stats,
                records=[{k: v for k, v in row.items() if k not in ("wall_sec", "memory_gib")} for row in records],
                initial=json.loads(raw["subval-step-0.json"]), final=json.loads(raw[last]),
                fla=[{key: row[key] for key in fla_keys} for row in fla], first_update=first_update, graphs=graphs,
                activation_calls=[r.get("lookup_swiglu_calls", 0) for r in fla],
                cache=cache, prefetches=prefetches, embedding=embedding_guards, tails=tails, sync=sync)


def compare(control, candidate):
    a, b = [arm["benchmark"] for arm in (control, candidate)]
    fields = ("input_tokens", "supervised_tokens", "timed_steps", "writer_pairs", "sampled_weights_sha256")
    checks = {key: a[key] == b[key] for key in fields}
    checks.update({key: control[key] == candidate[key]
                   for key in ("design", "schedule", "records", "initial", "final", "fla", "first_update")})
    durations = [value["seconds"] for value in (a, b)]
    setup = [max((r["math_cache_build_seconds"] for r in arm["cache"]), default=0)
             for arm in (control, candidate)]
    return dict(
        arms=[control["name"], candidate["name"]],
        audit=checks,
        work={key: a[key] for key in fields if key != "sampled_weights_sha256"},
        positions_per_second=[value["input_tokens_per_second"] for value in (a, b)],
        speedup_pct=100 * (durations[0] / durations[1] - 1),
        speedup_with_cache_setup_pct=100 * ((durations[0] + setup[0]) / (durations[1] + setup[1]) - 1),
        peak_reserved_gib=[value["max_reserved_gib"] for value in (a, b)],
        peak_allocated_gib=[value.get("max_allocated_gib") for value in (a, b)],
        candidate_lookup_calls=candidate["activation_calls"],
        candidate_route_width_reads=[r["prefetched_route_widths"] for r in candidate["prefetches"]],
        candidate_writer_graphs=candidate["graphs"],
        candidate_embedding=candidate["embedding"],
        cache_setup_seconds=setup,
    )


def compare_tails(control, candidate):
    pair = compare(control, candidate)
    fixed = ("input_tokens", "supervised_tokens", "timed_steps", "writer_pairs", "design", "initial", "fla")
    if not all(pair["audit"][key] for key in fixed):
        raise ValueError(f"Mismatched data, initial quality or FLA in {pair['arms']}")
    counts = ("step", "lr", "math_supervised_tokens", "fineweb_supervised_tokens")
    for a, b in zip(control["records"], candidate["records"], strict=True):
        if any(a[key] != b[key] for key in counts):
            raise ValueError(f"Mismatched training schedule in {pair['arms']} at step {a['step']}")
    quality_fields = ("subval_deep_ce", "subval_inter_ce", "subval_short_ce", "fineweb_1024_ce",
                      "subval_realized_decode_deep_rate", "subval_route_spearman_kl")
    quality = {key: [arm["final"][key] for arm in (control, candidate)] for key in quality_fields}
    if (control["final"]["subval_math_tokens"] != candidate["final"]["subval_math_tokens"]
            or not all(math.isfinite(v) for values in quality.values() for v in values)):
        raise ValueError(f"Invalid paired evaluation in {pair['arms']}")
    differences = {key: values[1] - values[0] for key, values in quality.items()}
    return dict(pair, final_quality=quality, final_quality_difference=differences,
                candidate_tail_dispatches=candidate["tails"])


def compare_dp4_sync(control, candidate):
    pair = compare(control, candidate)
    for key in ("positions_per_second", "speedup_pct", "speedup_with_cache_setup_pct"):
        # The endpoint hashes synchronize and copy full model states to the host.
        pair.pop(key)
    for tag, arm in (("control", control), ("candidate", candidate)):
        for field in ("gradients_sha256", "parameters_sha256"):
            pair["audit"][f"{tag}_all_ranks_{field}"] = all(
                len({r["updates"][step][field] for r in arm["sync"]}) == 1
                for step in arm["sync"][0]["updates"])
    pair["audit"]["synchronized_updates"] = [r["updates"] for r in control["sync"]] == [
        r["updates"] for r in candidate["sync"]]
    return dict(pair, dp4_sync={"control": control["sync"], "candidate": candidate["sync"]})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("job")
    parser.add_argument("--protocol", choices=("route-cache", "swiglu", "writer-graph", "writer-blocks", "embedding",
                                               "tail", "tail-packed-long", "deferred-math-dp4"),
                        required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.protocol == "tail":
        order = ("route-cache", "route-tail-packed", "route-tail-split-projections",
                 "route-tail-split-projections", "route-tail-packed", "route-cache")
    elif args.protocol == "tail-packed-long":
        order = ("route-tail-packed", "route-cache")
    elif args.protocol == "deferred-math-dp4":
        order = ("route-cache", "route-deferred-math")
    else:
        start, changed = {"route-cache": ("route-base", "route-cache"), "swiglu": ("route-cache", "route-lookup"),
                      "writer-graph": ("route-cache", "route-graph"),
                      "writer-blocks": ("route-cache", "route-graph"),
                      "embedding": ("route-cache", "route-embed")}[args.protocol]
        order = (start, changed, changed, start)
    graph_embedding = {"writer-graph": True, "writer-blocks": False}.get(args.protocol)
    arms = []
    with tarfile.open(args.archive) as archive:
        if archive.extractfile(f"{args.job}/finished").read().strip() != b"0":
            raise ValueError("The remote benchmark did not complete successfully")
        for i, policy in enumerate(order, 1):
            name = f"qwen-middle-dp4-{i}-{policy}"
            tail = ("separate" if policy == "route-cache" else policy.removeprefix("route-tail-"))
            arms.append(load_arm(archive, args.job, name, policy, args.out / name,
                                 graph_embedding=graph_embedding, sparse_embedding=args.protocol == "embedding",
                                 tail_mode=tail if args.protocol.startswith("tail") else None,
                                 dp4_sync=args.protocol == "deferred-math-dp4"))
    if args.protocol == "tail":
        pairs = [compare_tails(arms[i], arms[j]) for i, j in ((0, 1), (5, 4), (0, 2), (5, 3))]
    elif args.protocol == "tail-packed-long":
        pairs = [compare_tails(arms[1], arms[0])]
    elif args.protocol == "deferred-math-dp4":
        pairs = [compare_dp4_sync(arms[0], arms[1])]
    else:
        pairs = [compare(arms[0], arms[1]), compare(arms[3], arms[2])]
    summary = dict(archive_sha256=sha256(args.archive.read_bytes()).hexdigest(), job=args.job, pairs=pairs,
                   exact=all(all(pair["audit"].values()) for pair in pairs))
    output = json.dumps(summary, indent=2, allow_nan=False) + "\n"
    (args.out / "summary.json").write_text(output)
    print(output, end="")
    if not args.protocol.startswith("tail") and not summary["exact"]:
        raise SystemExit("The stress pairs differed in scheduled work or training state")


if __name__ == "__main__":
    main()
