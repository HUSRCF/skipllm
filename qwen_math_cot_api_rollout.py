"""Recover the training questions missing from the archived 27B batch."""

import argparse
import fcntl
import getpass
import hashlib
import http.client
import json
import signal
import subprocess
import sys
import time
from collections import Counter
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from pathlib import Path
from threading import Event, Lock
from urllib.error import HTTPError, URLError
from urllib.request import HTTPRedirectHandler, Request, build_opener

from qwen_math_cot_hipfire_rollout import COMPACT_TEACHER_SYSTEM
from teacher_rollouts import digest, read_jsonl, write_jsonl


HOST = "developer.amd.com.cn"
API_PATH = "/radeon/api/v1/chat/completions"
MODEL = "Qwen3.8-Flash-Next"
ORIGIN = "v3_amd_flash_next"
PROMPTS = "rollout-prompts.jsonl"
KEY = "rollout-key.jsonl"


class TemporaryAPIError(RuntimeError):
    pass


class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


class RequestPacer:
    def __init__(self, requests_per_minute):
        self.interval = 60.0 / requests_per_minute
        self.next_start = 0.0
        self.lock = Lock()

    def wait(self):
        with self.lock:
            time.sleep(max(0.0, self.next_start - time.monotonic()))
            self.next_start = time.monotonic() + self.interval


def prepare(source, triage, subset):
    source_plan = source / "plan.json"
    original = json.loads(source_plan.read_text())
    wanted = {row["source_id"] for row in read_jsonl(triage) if row["primary_status"] == "uncovered_by_27b"}
    if not wanted or any(qid.split(":")[1] != "train" for qid in wanted):
        raise ValueError("Expected the missing training IDs from the rollout handoff")
    selected = {}
    for name in (PROMPTS, KEY):
        original_file = source / name
        if digest(original_file) != original["sha256"][name]:
            raise ValueError(f"Original v3 file failed checksum verification: {name}")
        selected[name] = sorted((row for row in read_jsonl(original_file) if row["id"] in wanted),
                                key=lambda row: row["id"])
        if [row["id"] for row in selected[name]] != sorted(wanted):
            raise ValueError(f"Missing or duplicate training IDs in {name}")
    prompts = selected[PROMPTS]
    if any(row["partition"] != "train" or row["source_split"] != "train"
           or [msg["role"] for msg in row["messages"]] != ["user"] for row in prompts):
        raise ValueError("Only registered training question messages can be sent to the teacher")

    subset.mkdir(exist_ok=True)
    plan_file = subset / "plan.json"
    plan = dict(original, version="v3-amd-flash-next-missing", teacher=f"amd/{MODEL}",
                rollout_origin=ORIGIN, source_v3_plan_sha256=digest(source_plan), handoff_sha256=digest(triage),
                endpoint=f"https://{HOST}{API_PATH}", teacher_system=COMPACT_TEACHER_SYSTEM,
                chat_template_kwargs={"enable_thinking": False}, pool_counts=dict(Counter(r["dataset"] for r in prompts)))
    if not plan_file.exists():
        for name, rows in selected.items():
            write_jsonl(subset / name, rows)
    for name, rows in selected.items():
        if read_jsonl(subset / name) != rows:
            raise ValueError(f"Saved subset differs from the handoff: {name}")
    plan["sha256"] = {name: digest(subset / name) for name in selected}
    if plan_file.exists():
        if json.loads(plan_file.read_text()) != plan:
            raise ValueError("Saved API recipe differs from the requested recipe")
    else:
        saved = plan_file.with_suffix(".tmp")
        saved.write_text(json.dumps(plan, indent=2, ensure_ascii=False) + "\n")
        saved.replace(plan_file)
    return prompts, plan


def send(payload, token, pacer, *, timeout=90):
    opener = build_opener(NoRedirect())
    request = Request(f"https://{HOST}{API_PATH}", data=json.dumps(payload).encode(),
                      headers={"Authorization": "Bearer " + token, "Content-Type": "application/json"})
    for attempt in range(5):
        pacer.wait()
        wait_seconds = 2 ** attempt
        try:
            try:
                reply = opener.open(request, timeout=timeout)
            except HTTPError as exc:
                reply = exc
            with reply:
                status = reply.getcode()
                body = reply.read(200_000)
                retry_after = reply.headers.get("Retry-After", "")
            if status == 200:
                return json.loads(body)
            reason = f"HTTP {status}"
            if status not in (408, 429) and status < 500:
                raise RuntimeError(f"AMD rejected the rollout request with {reason}")
            if status == 429:
                try:
                    error = json.loads(body).get("error")
                except ValueError:
                    error = None
                detail = error.get("message", "") if isinstance(error, dict) else (error or "")
                detail = str(detail).replace(token, "[redacted]").replace("\n", " ")[:360]
                if detail:
                    reason += f" {detail}"
                wait_seconds = 30 * (attempt + 1)
            if retry_after.isdecimal():
                wait_seconds = max(wait_seconds, int(retry_after))
        except (http.client.HTTPException, OSError) as exc:
            cause = exc.reason if isinstance(exc, URLError) else exc
            reason = type(cause).__name__
        if attempt < 4:
            if wait_seconds > 1800:
                raise RuntimeError(f"AMD asked for a {wait_seconds}s wait ({reason})")
            print(f"API retry in {wait_seconds}s ({reason})", flush=True)
            time.sleep(wait_seconds)
    raise TemporaryAPIError(f"AMD rollout request exhausted retries ({reason})")


def generation_cap(plan, qid):
    limits = plan.get("generation_cap_by_id")
    return plan["generation_cap"] if limits is None else limits[qid]


def sample(row, slot, plan, token, pacer):
    qid = row["id"]
    maximum = generation_cap(plan, qid)
    seed = int.from_bytes(hashlib.sha256(f"379:{qid}:{slot}".encode()).digest()[:4], "big") >> 1
    reply = send(dict(model=MODEL, messages=[{"role": "system", "content": plan["teacher_system"]}, *row["messages"]],
                      chat_template_kwargs=plan["chat_template_kwargs"], max_tokens=maximum,
                      temperature=plan["temperature"], top_p=plan["top_p"], seed=seed, n=1, stream=False),
                 token, pacer, timeout=plan.get("request_timeout_seconds", 90))
    if reply.get("model") not in (MODEL, f"amd/{MODEL}", plan["teacher"]) or len(reply.get("choices") or []) != 1:
        raise RuntimeError(f"Unexpected teacher or response schema for {qid}/{slot}")
    choice, = reply["choices"]
    message = choice.get("message") or {}
    usage = reply.get("usage") or {}
    reasoning_tokens = (usage.get("completion_tokens_details") or {}).get("reasoning_tokens")
    reasoning = any(message.get(name) for name in ("reasoning_content", "reasoning", "reasoning_details"))
    return dict(id=qid, sample=slot, origin=plan.get("rollout_origin", ORIGIN), seed=seed, model=reply["model"],
                text=message.get("content") or "",
                finish_reason=choice.get("finish_reason"), generation_cap=maximum,
                completion_tokens=usage.get("completion_tokens"), prompt_tokens=usage.get("prompt_tokens"),
                reasoning_tokens=reasoning_tokens, reasoning_content=bool(reasoning or reasoning_tokens),
                request_id=reply.get("id"), cost=usage.get("cost"))


def collect(raw, prompts, plan, workers, pacer, stop_requested, *, defer_transient=False):
    keys = {(r["id"], slot) for r in prompts for slot in range(plan["samples_per_question"])}
    done = set()
    if raw.exists():
        content = raw.read_bytes()
        complete = content.rfind(b"\n") + 1
        if complete != len(content):
            with raw.open("r+b") as stream:
                stream.truncate(complete)
        for line in content[:complete].splitlines():
            record = json.loads(line)
            key = record["id"], record["sample"]
            if (key not in keys or key in done or record["origin"] != plan.get("rollout_origin", ORIGIN)
                    or record["generation_cap"] != generation_cap(plan, record["id"])):
                raise ValueError("Saved API responses differ from the registered recipe")
            done.add(key)
    if done == keys:
        return True
    token = getpass.getpass("AMD API token (silent): ") if sys.stdin.isatty() else sys.stdin.readline().strip()
    if not token:
        raise ValueError("The AMD API credential is required")
    jobs = ((row, slot) for row in prompts for slot in range(plan["samples_per_question"])
            if (row["id"], slot) not in done)
    print(f"Sampling {len(keys)} slots for {len(prompts)} training questions, {len(done)} already recorded, "
          f"{workers} workers at up to {60 / pacer.interval:g} requests/min", flush=True)
    failure = None
    deferred = None
    consecutive_failures = 0
    with raw.open("a", encoding="utf-8", buffering=1) as sink, ThreadPoolExecutor(workers) as pool:
        active = {pool.submit(sample, *item, plan, token, pacer) for item in (next(jobs, None) for _ in range(workers))
                  if item is not None}
        while active:
            finished, active = wait(active, return_when=FIRST_COMPLETED)
            for future in finished:
                try:
                    row = future.result()
                except TemporaryAPIError as exc:
                    deferred = exc
                    consecutive_failures += 1
                    if not defer_transient or consecutive_failures >= workers:
                        failure = failure or exc
                    continue
                except (RuntimeError, ValueError, KeyError) as exc:
                    failure = failure or exc
                    continue
                consecutive_failures = 0
                sink.write(json.dumps(row) + "\n")
                done.add((row["id"], row["sample"]))
                if len(done) == 1 or len(done) % 20 == 0:
                    print(f"{len(done)}/{len(keys)} samples recorded", flush=True)
            if failure is None and not stop_requested.is_set():
                for _ in finished:
                    item = next(jobs, None)
                    if item is not None:
                        active.add(pool.submit(sample, *item, plan, token, pacer))
    if failure is not None:
        raise failure
    if stop_requested.is_set():
        print(f"Drained in-flight requests with {len(done)}/{len(keys)} samples saved", flush=True)
        return False
    if deferred is not None:
        print(f"{len(keys) - len(done)} samples remain after transient API errors", flush=True)
        raise deferred
    if done != keys:
        raise RuntimeError("The registered API rollout is incomplete")
    print(f"Completed {len(done)}/{len(keys)} samples", flush=True)
    return True


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "triage", "out", "legacy", "tokenizer"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--requests-per-minute", type=int, default=19)
    args = parser.parse_args()
    if args.workers < 1 or args.requests_per_minute < 1:
        parser.error("Workers and requests per minute must be positive")
    stop_requested = Event()
    signal.signal(signal.SIGTERM, lambda *_: stop_requested.set())
    args.out.mkdir(parents=True, exist_ok=True)
    with (args.out / "run.lock").open("a") as lease:
        fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
        subset, raw = args.out / "subset", args.out / "raw.jsonl"
        prompts, plan = prepare(args.source, args.triage, subset)
        pacer = RequestPacer(args.requests_per_minute)
        if not collect(raw, prompts, plan, args.workers, pacer, stop_requested):
            raise SystemExit(75)
        verified = args.out / "verification"
        summary = verified / "summary.json"
        if summary.is_file():
            if json.loads(summary.read_text())["raw_sha256"] != {str(raw): digest(raw)}:
                raise ValueError("Existing verification belongs to a different rollout")
        else:
            subprocess.run([sys.executable, str(Path(__file__).with_name("qwen_math_cot_v3.py")), "verify",
                            "--data", str(subset), "--legacy", str(args.legacy), "--raw", str(raw),
                            "--tokenizer", str(args.tokenizer), "--out", str(verified)], check=True)


if __name__ == "__main__":
    main()
