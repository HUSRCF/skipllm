"""Execute standard-library Python solutions against sealed function or stdin cases."""

import ast
import json
import re
import signal
import subprocess
import sys
import tempfile
import time
from pathlib import Path


OUTPUT_LIMIT = 65_536
FORBIDDEN_IMPORTS = {
    "asyncio", "builtins", "ctypes", "ftplib", "http", "importlib", "multiprocessing",
    "os", "pathlib", "pickle", "platform", "resource", "shutil", "signal", "socket",
    "ssl", "subprocess", "tempfile", "threading", "urllib",
}
FENCE = re.compile(r"^```(?:python|py)?[ \t]*\n(.*?)^```[ \t]*$", re.M | re.S | re.I)
SPECIAL = re.compile(r"</?think>|<\|[^|\n]+\|>", re.I)
FUNCTION_RUNNER = r"""
import ast
import json
import sys

function, cases = json.load(sys.stdin)
with open('/work/solution.py', encoding='utf-8') as source:
    program = compile(source.read(), '/work/solution.py', 'exec')
scope = {'__name__': 'solution'}
exec(program, scope)
results = []
for arguments, keywords in cases:
    args = [ast.literal_eval(value) for value in arguments]
    kwargs = {key: ast.literal_eval(value) for key, value in keywords.items()}
    results.append(repr(scope[function](*args, **kwargs)))
print(json.dumps(results))
"""
STDIO_RUNNER = r"""
import json
import signal
import subprocess
import sys
import tempfile

outputs = []
for text in json.load(sys.stdin):
    with tempfile.TemporaryFile() as out:
        try:
            process = subprocess.run([sys.executable, '-I', '-S', '-B', '/work/solution.py'],
                                     input=text.encode(), stdout=out, stderr=subprocess.DEVNULL,
                                     timeout=2.5)
        except subprocess.TimeoutExpired:
            print(json.dumps(['timeout', []]))
            break
        if out.tell() >= 65536 or process.returncode == -signal.SIGXFSZ:
            print(json.dumps(['output_limit', []]))
            break
        if process.returncode == -signal.SIGXCPU:
            print(json.dumps(['timeout', []]))
            break
        if process.returncode:
            print(json.dumps(['runtime_error', []]))
            break
        out.seek(0)
        try:
            outputs.append(out.read(65536).decode())
        except UnicodeDecodeError:
            print(json.dumps(['invalid_output', []]))
            break
else:
    print(json.dumps(['ok', outputs]))
"""


def parse_program(source):
    tree = ast.parse(source)
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            modules = [name.name.split(".")[0] for name in node.names]
        elif isinstance(node, ast.ImportFrom):
            modules = [(node.module or "").split(".")[0]]
            if node.level:
                raise ValueError("relative import")
        else:
            continue
        if any(m not in sys.stdlib_module_names or m in FORBIDDEN_IMPORTS for m in modules):
            raise ValueError("unsupported import")
    return tree


def extract_program(text):
    text = text.strip()
    if SPECIAL.search(text):
        raise ValueError("control token")
    blocks = list(FENCE.finditer(text))
    if not blocks:
        return text, f"```python\n{text}\n```"
    if len(blocks) != 1 or text[blocks[0].end():].strip() or text.count("```") != 2:
        raise ValueError("expected one final Python block")
    code = blocks[0][1].rstrip()
    prefix = text[:blocks[0].start()].strip()
    completion = f"```python\n{code}\n```"
    return code, f"{prefix}\n{completion}" if prefix else completion


def resolve_name(node, names):
    if isinstance(node, ast.Name):
        return names.get(node.id, node)
    return node


def literal(node, names):
    return repr(ast.literal_eval(resolve_name(node, names)))


def read_assert(check, names):
    expr = check.test
    if not isinstance(expr, ast.Compare) or len(expr.ops) != 1 or not isinstance(expr.ops[0], ast.Eq):
        raise ValueError("expected literal equality")
    call, result = resolve_name(expr.left, names), resolve_name(expr.comparators[0], names)
    if not isinstance(call, ast.Call):
        call, result = result, call
    if not isinstance(call, ast.Call) or not isinstance(call.func, ast.Name):
        raise ValueError("expected a named function call")
    if any(keyword.arg is None for keyword in call.keywords):
        raise ValueError("expanded keyword arguments")
    return call.func.id, {
        "args": [literal(arg, names) for arg in call.args],
        "kwargs": {kw.arg: literal(kw.value, names) for kw in call.keywords},
        "expected": literal(result, names),
    }


def function_checks(source, *, pytest_style=False):
    if pytest_style:
        body = ast.parse(source).body
        tests = [node for node in body if isinstance(node, ast.FunctionDef) and node.name.startswith("test_")]
        if not tests or any(not isinstance(node, (ast.Import, ast.ImportFrom, ast.FunctionDef)) for node in body):
            raise ValueError("unsupported test module")
        suites = [test.body for test in tests]
        if any(test.decorator_list or test.args.args or test.args.kwonlyargs for test in tests):
            raise ValueError("fixture or parametrized suite")
    else:
        suites = [ast.parse(line).body for line in source]
    entry = None
    cases = {}
    for suite in suites:
        names = {}
        for node in suite:
            if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
                variable = node.targets[0].id
                if variable in names:
                    raise ValueError("reassigned test variable")
                names[variable] = resolve_name(node.value, names)
                continue
            if isinstance(node, ast.Expr) and isinstance(node.value, ast.Constant) and isinstance(node.value.value, str):
                continue
            if not isinstance(node, ast.Assert):
                raise ValueError("unsupported test statement")
            name, case = read_assert(node, names)
            if entry is not None and entry != name:
                raise ValueError("multiple entry points")
            entry = name
            key = json.dumps([case["args"], case["kwargs"]], sort_keys=True)
            if key in cases and cases[key]["expected"] != case["expected"]:
                raise ValueError("conflicting expected outputs")
            cases[key] = case
    return entry, list(cases.values())


def normalize_stdout(text):
    return "\n".join(line.rstrip() for line in text.splitlines()).rstrip("\n")


def sandbox_run(path, args, data, timeout=2.5, *, cpu_seconds=2, memory_mib=512):
    sandbox = ["bwrap", "--unshare-all", "--die-with-parent", "--new-session", "--clearenv",
               "--setenv", "PATH", "/usr/bin", "--setenv", "PYTHONHASHSEED", "0",
               "--ro-bind", "/usr", "/usr", "--ro-bind", "/lib", "/lib",
               "--ro-bind", "/lib64", "/lib64", "--dev", "/dev", "--proc", "/proc",
               "--tmpfs", "/tmp", "--dir", "/work", "--ro-bind", str(path), "/work/solution.py",
               "--chdir", "/work", "--", "/usr/bin/prlimit", f"--as={memory_mib * 2**20}",
               f"--cpu={cpu_seconds}:{cpu_seconds + 1}",
               f"--fsize={OUTPUT_LIMIT}", "--nofile=48", "--nproc=32", "--",
               "/usr/bin/python3", "-I", "-S", "-B", *args]
    with tempfile.TemporaryFile() as out, tempfile.TemporaryFile() as err:
        try:
            process = subprocess.run(sandbox, input=data.encode(), stdout=out, stderr=err, timeout=timeout)
        except subprocess.TimeoutExpired:
            return "timeout", ""
        err.seek(0)
        stderr = err.read(1024)
        if stderr.startswith((b"bwrap:", b"prlimit:")):
            raise RuntimeError(stderr.decode(errors="replace"))
        if out.tell() >= OUTPUT_LIMIT or process.returncode in {-signal.SIGXFSZ, 128 + signal.SIGXFSZ}:
            return "output_limit", ""
        if process.returncode in {-signal.SIGXCPU, 128 + signal.SIGXCPU}:
            return "timeout", ""
        if process.returncode:
            return "runtime_error", ""
        out.seek(0)
        try:
            return "ok", out.read(OUTPUT_LIMIT).decode()
        except UnicodeDecodeError:
            return "invalid_output", ""


def grade_program(code, key):
    try:
        tree = parse_program(code)
    except (SyntaxError, ValueError, RecursionError):
        return "invalid_program", 0
    function = key.get("function")
    if function is not None and not any(isinstance(node, ast.FunctionDef) and node.name == function for node in tree.body):
        return "missing_function", 0
    with tempfile.TemporaryDirectory(prefix="skipllm-code-judge-") as directory:
        path = Path(directory) / "solution.py"
        path.write_text(code, encoding="utf-8")
        if function is not None:
            data = json.dumps([function, [[case["args"], case["kwargs"]] for case in key["cases"]]])
            status, output = sandbox_run(path, ["-c", FUNCTION_RUNNER], data)
            if status != "ok":
                return status, 0
            try:
                values = json.loads(output)
                if not isinstance(values, list):
                    return "invalid_output", 0
                passed = sum(ast.literal_eval(actual) == ast.literal_eval(case["expected"])
                             for actual, case in zip(values, key["cases"], strict=True))
            except (ValueError, SyntaxError, TypeError, RecursionError):
                return "invalid_output", 0
            return ("pass" if passed == len(key["cases"]) else "wrong_output"), passed
        cases = key["cases"]
        deadline = time.monotonic() + 8.0
        passed = 0
        for batch in (cases[:3], cases[3:]):
            if not batch:
                continue
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                return "timeout", passed
            status, output = sandbox_run(path, ["-c", STDIO_RUNNER], json.dumps([c["stdin"] for c in batch]), remaining)
            if status != "ok":
                return status, passed
            try:
                status, actual = json.loads(output)
                if status != "ok":
                    return status, passed
                for text, case in zip(actual, batch, strict=True):
                    normalized = normalize_stdout(text)
                    if key.get("trim_outer_blank_lines"):
                        normalized = normalized.strip("\n")
                    if normalized != case["stdout"]:
                        return "wrong_output", passed
                    passed += 1
            except (ValueError, TypeError, AttributeError):
                return "invalid_output", passed
    return "pass", len(key["cases"])


def grade_trace(text, key):
    if SPECIAL.search(text):
        return "invalid_format", 0
    lines = text.strip().splitlines()
    if not lines or not lines[-1].startswith("#### "):
        return "invalid_format", 0
    try:
        answer = ast.literal_eval(lines[-1][5:].strip())
        expected = ast.literal_eval(key["expected"])
        correct = repr(answer) == repr(expected)
    except (ValueError, SyntaxError, TypeError, RecursionError):
        return "invalid_output", 0
    return ("pass", 1) if correct else ("wrong_output", 0)


def smoke():
    function, cases = function_checks(["assert add(1, 2) == 3", "assert add(-3, 1) == -2"])
    key = {"function": function, "cases": cases}
    assert grade_program("def add(a, b):\n    return a + b", key) == ("pass", 2)
    assert grade_program("def add(a, b):\n    return 0", key) == ("wrong_output", 0)
    key = {"cases": [{"stdin": "4 5\n", "stdout": "9"}, {"stdin": "-2 1\n", "stdout": "-1"}]}
    assert grade_program("print(sum(map(int, input().split())))", key) == ("pass", 2)
    assert grade_program("print(9)", key) == ("wrong_output", 1)
    assert grade_program("while True: pass", key)[0] == "timeout"
    assert grade_program("print('x' * 1000000)", key)[0] == "output_limit"
    assert grade_trace("Add the inputs.\n#### 9", {"expected": "9"}) == ("pass", 1)
    assert grade_trace("#### [True]", {"expected": "[1]"}) == ("wrong_output", 0)
    print("Function, stdin, literal trace, wrong output, CPU timeout and output limit verified", flush=True)


if __name__ == "__main__":
    smoke()
