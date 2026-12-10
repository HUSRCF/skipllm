"""Recover KodCode's callable interface without putting unit-test values in the prompt."""

import ast
import copy
import hashlib
import inspect
import json
from pathlib import Path

from teacher_rollouts import digest


CALLABLE_SYSTEM = (
    "Implement a Python 3 function using only the standard library. Use the exact signature in the task's "
    "callable interface. The caller supplies Python arguments and checks the returned value. Treat the "
    "problem's input and output sections as descriptions of those arguments and result. Return one complete "
    "fenced Python block."
)


def read_references(plan_path, prompts):
    import pyarrow.parquet as pq

    roster = {(p["source_id"], p["reference_sha256"]): p["id"] for p in prompts}
    if len(roster) != len(prompts) or any(p["source"] != "kodcode" for p in prompts):
        raise ValueError("Expected unique, pinned KodCode source entries")
    ids = {source for source, _ in roster}
    references = {}
    plan = json.loads(Path(plan_path).read_text())
    for source in plan["kodcode_sources"]:
        path = Path(source["path"])
        if path.stat().st_size != source["bytes"] or digest(path) != source["sha256"]:
            raise ValueError(f"KodCode source shard changed: {path}")
        for batch in pq.ParquetFile(path).iter_batches(batch_size=256, columns=["question_id", "solution"]):
            for row in batch.to_pylist():
                sid, solution = str(row["question_id"]), row["solution"]
                if sid not in ids or not isinstance(solution, str):
                    continue
                linked = roster.get((sid, hashlib.sha256(solution.encode()).hexdigest()))
                if linked is not None:
                    references[linked] = solution
        if len(references) == len(roster):
            break
    if len(references) != len(roster):
        raise ValueError(f"Unable to recover {len(roster) - len(references)} pinned references")
    return references


def entry_args(source, name):
    matches = [node for node in ast.parse(source).body if isinstance(node, ast.FunctionDef) and node.name == name]
    if len(matches) != 1:
        raise ValueError("Expected one top-level callable definition")
    return matches[0].args


def accepts_test_calls(args, key):
    positional = args.posonlyargs + args.args
    required = len(positional) - len(args.defaults)
    param = inspect.Parameter
    argspec = []
    for i, value in enumerate(positional):
        kind = param.POSITIONAL_ONLY if i < len(args.posonlyargs) else param.POSITIONAL_OR_KEYWORD
        default = param.empty if i < required else None
        argspec.append(param(value.arg, kind, default=default))
    if args.vararg:
        argspec.append(param(args.vararg.arg, param.VAR_POSITIONAL))
    for value, default in zip(args.kwonlyargs, args.kw_defaults, strict=True):
        argspec.append(param(value.arg, param.KEYWORD_ONLY, default=param.empty if default is None else None))
    if args.kwarg:
        argspec.append(param(args.kwarg.arg, param.VAR_KEYWORD))
    signature = inspect.Signature(argspec)
    for case in key["cases"]:
        try:
            signature.bind(*([None] * len(case["args"])), **dict.fromkeys(case["kwargs"]))
        except TypeError:
            return False
    return True


def callable_header(reference, key):
    entry = key["function"]
    args = copy.deepcopy(entry_args(reference, entry))
    if not accepts_test_calls(args, key):
        raise ValueError("Reference signature does not bind every original test call")
    for default in args.defaults + [value for value in args.kw_defaults if value is not None]:
        ast.literal_eval(default)
    for value in args.posonlyargs + args.args + args.kwonlyargs + [args.vararg, args.kwarg]:
        if value is not None:
            value.annotation = None

    returns = sorted({type(ast.literal_eval(case["expected"])).__name__ for case in key["cases"]})
    return f"def {entry}({ast.unparse(args)}):", returns


def with_callable_interface(prompt, key, reference, tokenizer, context):
    header, returns = callable_header(reference, key)
    user = (f"Callable interface: `{header}`\n"
            f"Return a Python value of type {' or '.join(returns)}. The problem statement follows.\n\n{prompt['stem']}")
    messages = [{"role": "system", "content": CALLABLE_SYSTEM}, {"role": "user", "content": user}]
    length = len(tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=True,
                                                enable_thinking=False, return_dict=False))
    limit = min(prompt["retry_generation_cap"], context - length - 1)
    if limit < 64:
        raise ValueError(f"Callable prompt leaves too little completion context for {prompt['id']}")
    return {**prompt, "messages": messages, "prompt_tokens": length, "retry_generation_cap": limit,
            "callable_interface": header, "prompt_format": "kodcode-reference-callable-v1"}
