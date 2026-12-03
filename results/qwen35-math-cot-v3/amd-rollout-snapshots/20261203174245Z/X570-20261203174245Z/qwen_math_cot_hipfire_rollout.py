"""Sample frozen training prompts through a local Hipfire HTTP service."""

import argparse
import fcntl
import hashlib
import json
import time
import urllib.error
import urllib.request
from pathlib import Path


COMPACT_TEACHER_SYSTEM = (
    "Output only compact mathematical steps, one short equation or deduction per line. "
    "Do not write introductory sentences, Markdown headings, bullet lists, or $$ display blocks. "
    "Keep the entire derivation under 6 lines before the final #### line."
)


def read_rows(path):
    with path.open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def sample(opener, url, payload):
    request = urllib.request.Request(url, data=json.dumps(payload).encode(), headers={"Content-Type": "application/json"})
    for attempt in range(3):
        try:
            with opener.open(request, timeout=180) as response:
                reply = json.load(response)
            break
        except urllib.error.HTTPError as error:
            if error.code < 500 and error.code != 429:
                detail = error.read(1024).decode(errors="replace")
                raise RuntimeError(f"Hipfire rejected request: HTTP {error.code} {detail}") from error
            if attempt == 2:
                raise
        except (urllib.error.URLError, TimeoutError):
            if attempt == 2:
                raise
        time.sleep(2 ** attempt)
    choice, = reply["choices"]
    message, usage = choice["message"], reply["usage"]
    reasoning = reply.get("hipfire", {}).get("reasoning", {}).get("mode")
    if reasoning not in (None, "disabled") or message.get("reasoning_content"):
        raise RuntimeError(f"Hipfire enabled reasoning unexpectedly: {reasoning}")
    if not isinstance(message.get("content"), str) or not 0 <= usage["completion_tokens"] <= payload["max_tokens"]:
        raise RuntimeError("Hipfire returned an invalid content or completion length")
    return {
        "text": message["content"],
        "finish_reason": choice["finish_reason"],
        "completion_tokens": usage["completion_tokens"],
        "prompt_tokens": usage["prompt_tokens"],
        "reasoning_mode": reasoning,
        "request_id": reply["id"],
        "decode_tok_s": reply.get("timings", {}).get("decode_tok_s"),
    }


def run(args):
    plan = json.loads(args.plan.read_text())
    with args.prompts.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != plan["sha256"][args.prompts.name]:
            raise ValueError("Prompt file SHA256 mismatch")
    if any(not 0 <= shard < args.num_shards for shard in args.shard):
        raise ValueError("Invalid shard index")
    rows = read_rows(args.prompts)
    rows.sort(key=lambda row: hashlib.sha256(row["id"].encode()).digest())
    if args.question or args.question_file:
        selected = set(args.question or [])
        if args.question_file:
            selected.update(args.question_file.read_text().splitlines())
        rows = [row for row in rows if row["id"] in selected]
        if len(rows) != len(selected):
            raise ValueError("Unknown requested training question")
    else:
        rows = [row for i, row in enumerate(rows) if i % args.num_shards in args.shard]
    planned = {(row["id"], slot) for row in rows for slot in range(plan["samples_per_question"])}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.with_suffix(".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        existing = read_rows(args.out) if args.out.exists() else []
        done = {(row["id"], row["sample"]) for row in existing}
        if len(done) != len(existing) or not done <= planned:
            raise ValueError("Existing output differs from the requested shard")
        if any(row["generation_cap"] != plan["generation_cap"] or row["model"] != args.model for row in existing):
            raise ValueError("Cannot append samples with a different generation recipe")
        url = f"http://127.0.0.1:{args.port}/v1/chat/completions"
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        print(f"starting {len(rows)} questions / {len(planned)} samples, {len(done)} complete", flush=True)
        completed = len(done)
        with args.out.open("a", encoding="utf-8", buffering=1) as sink:
            for row in rows:
                for slot in range(plan["samples_per_question"]):
                    ident = row["id"], slot
                    if ident in done:
                        continue
                    seed = int.from_bytes(hashlib.sha256(f"379:{ident[0]}:{slot}".encode()).digest()[:4], "big") >> 1
                    reply = sample(opener, url, {
                        "model": args.model,
                        "messages": [{"role": "system", "content": COMPACT_TEACHER_SYSTEM}, *row["messages"]],
                        "chat_template_kwargs": {"enable_thinking": False},
                        "max_tokens": plan["generation_cap"],
                        "temperature": plan["temperature"],
                        "top_p": plan["top_p"],
                        "seed": seed,
                        "n": 1,
                    })
                    record = {"id": ident[0], "sample": slot, "seed": seed, "model": args.model,
                              "generation_cap": plan["generation_cap"], **reply}
                    sink.write(json.dumps(record, ensure_ascii=False) + "\n")
                    completed += 1
                    if completed == len(done) + 1 or completed % 20 == 0:
                        print(f"{completed}/{len(planned)} samples", flush=True)
        print(f"completed {completed}/{len(planned)} samples", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--prompts", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--shard", type=int, nargs="+", default=[0])
    parser.add_argument("--question", action="append", help="Select exact question IDs for smoke tests")
    parser.add_argument("--question-file", type=Path, help="Use a fixed list of question IDs, one per line")
    run(parser.parse_args())


if __name__ == "__main__":
    main()
