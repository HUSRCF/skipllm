"""Dispatch one 9B evaluation arm while accepting asynchronously imported shards."""

import time
from collections import Counter, deque

from native_reader_gpu_availability import gpu_uuids
from native_reader_qwen35_pilot import write_json
from teacher_rollouts import digest


def dispatch(engine, plan, devices):
    run = engine.RUN
    arm, = plan["arms"]
    groups = {group: [(group, arm, i) for i in range(spec["shards"])]
              for group, spec in plan["groups"].items()}
    folders = {task: engine.shard_directory(plan, task) for tasks in groups.values() for task in tasks}
    pending = deque(folders)
    plan_sha = digest(run / "evaluation-plan.json")
    uuids = gpu_uuids(devices)
    active, scorers, score_status, failed = {}, {}, {}, {}
    attempts = Counter()
    next_report = 0.0

    def published(group):
        path = run / "decode" / group / "summary.json"
        if not path.is_file():
            return False
        result = engine.read(path)
        if result["plan_sha256"] != plan_sha or result["arm"] != arm:
            raise ValueError(f"Existing score differs from the evaluation plan: {path}")
        return True

    try:
        while True:
            complete = {task for task, folder in folders.items() if (folder / "raw.jsonl").is_file()}
            for task in complete:
                failed.pop(task, None)
            for uuid, (task, worker, log, lease) in list(active.items()):
                rc = worker.poll()
                if rc is None:
                    continue
                del active[uuid]
                log.close()
                lease.close()
                if task not in complete:
                    if attempts[task] < 2:
                        pending.appendleft(task)
                    else:
                        failed[task] = rc

            for group, worker in list(scorers.items()):
                if (rc := worker.poll()) is not None:
                    del scorers[group]
                    score_status[group] = f"score_exit_{rc}" if rc else "missing_summary"

            for group, tasks in groups.items():
                if published(group):
                    score_status[group] = "complete"
                elif group not in scorers:
                    previous = score_status.get(group)
                    if previous == "missing_summary" or (previous or "").startswith("score_exit_"):
                        continue
                    if any(task in failed for task in tasks):
                        score_status[group] = "failed_decode_shard"
                    else:
                        score_status.pop(group, None)
                        needs_primary = group == "math-canonical-extra" and score_status.get("math-primary") != "complete"
                        if not needs_primary and all(task in complete for task in tasks):
                            scorers[group] = engine.score(group)

            pending = deque(task for task in pending if task not in complete)
            for uuid in uuids:
                if not pending:
                    break
                if uuid in active or (reservation := engine.reserve_idle((uuid,))) is None:
                    continue
                lease = reservation[1]
                task = pending.popleft()
                if (folders[task] / "raw.jsonl").is_file():
                    lease.close()
                    continue
                try:
                    process, log = engine.launch(plan, task, uuid)
                except BaseException:
                    lease.close()
                    raise
                attempts[task] += 1
                active[uuid] = task, process, log, lease

            running = bool(active or pending or scorers)
            newly_complete = any(task not in complete and (folder / "raw.jsonl").is_file()
                                 for task, folder in folders.items())
            if time.monotonic() >= next_report or not running:
                write_json(run / "progress.json", {
                    "updated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                    "panels": {g: {"total_shards": len(tasks),
                                   "finished_shards": sum(task in complete for task in tasks),
                                   "scoring": g in scorers, "score_status": score_status.get(g)}
                               for g, tasks in groups.items()},
                    "active": {uuid: {"group": t[0], "arm": t[1], "shard": t[2], "pid": p.pid}
                               for uuid, (t, p, _, _) in active.items()},
                    "failed": [{"task": task, "exit": status} for task, status in failed.items()],
                })
                next_report = time.monotonic() + 15
            if not running:
                if newly_complete:
                    continue
                break
            time.sleep(5)
    finally:
        for _, process, log, lease in active.values():
            try:
                if process.poll() is None:
                    process.terminate()
                    process.wait(timeout=30)
            finally:
                log.close()
                lease.close()
        for process in scorers.values():
            if process.poll() is None:
                process.terminate()
                process.wait(timeout=30)

    if failed or any(score_status.get(group) != "complete" for group in groups):
        raise RuntimeError(f"Incomplete 9B evaluation: {score_status}, failed shards: {list(failed)}")
    write_json(run / "complete.json", {"eval_plan_sha256": plan_sha, "reports": score_status})
