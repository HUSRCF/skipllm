"""Extend the benchmark copy with per-replay-forward memory samples."""

from instrument import replace_once, trainer

replace_once(
    trainer,
    "    raw_model._bench_middle_counts = {}\n",
    "    raw_model._bench_middle_counts = {}\n"
    "    replay_forward_memory = []\n",
)
replace_once(
    trainer,
    "                route_term = a.route_weight * fw_route if a.seam_only else fw_route\n",
    """                if timed_start is not None:
                    replay_forward_memory.append(dict(
                        step=step, microbatch=micro, allocated=torch.cuda.memory_allocated(device),
                        reserved=torch.cuda.memory_reserved(device),
                    ))
                route_term = a.route_weight * fw_route if a.seam_only else fw_route
""",
)
replace_once(
    trainer,
    '        write_json(a.out / f"benchmark-middle-rank-{rank}.json", [\n',
    '        write_json(a.out / f"benchmark-replay-memory-rank-{rank}.json", replay_forward_memory)\n'
    '        write_json(a.out / f"benchmark-middle-rank-{rank}.json", [\n',
)
