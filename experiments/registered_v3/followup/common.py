"""CPU-only checks. Never import a runner, acquire a GPU lock, or open an answer key."""
import os
os.environ.update(CUDA_VISIBLE_DEVICES="", HIP_VISIBLE_DEVICES="", ROCR_VISIBLE_DEVICES="",
                  HF_HUB_OFFLINE="1", TOKENIZERS_PARALLELISM="false")
import hashlib
import json
from pathlib import Path
import torch

ROOT = Path(__file__).resolve().parents[3]
EXT = ROOT / "results/qwen35-v3-external-baselines-20261218"
OLD = ROOT / "results/qwen35-08b-v3-endgame"
PLAN = ROOT / "results/qwen35-v3-registered-v2-final-test/evaluation-plan.json"
PLAN_SHA = "4ebb124e422177c5afdd3ca7a5612d07548975456b9cfd301d60cc6a064b5f3b"
REG = Path(os.environ.get("SKIPLLM_REGISTERED_V2", "registered-v2"))
OUT = ROOT / "results/qwen35-v3-followup-20261219"
DECODE = dict(strategy="greedy", enable_thinking=False, batch_size=1,
              max_new_tokens=384, router="joint", shards_per_arm=32)


def require(ok, message):
    if not ok:
        raise ValueError(message)


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def checked(path, digest):
    require(sha(path) == digest, f"SHA256 mismatch for {path.name}")
    return json.loads(path.read_bytes())


def rows(path, digest, n):
    require(sha(path) == digest, f"SHA256 mismatch for {path.name}")
    with path.open() as lines:
        data = [json.loads(line) for line in lines]
    by_id = {r["id"]: r for r in data}
    require(len(by_id) == len(data) == n, f"Duplicates or missing rows in {path.name}")
    return by_id


def fingerprint(ids):
    return hashlib.sha256(json.dumps(list(ids), separators=(",", ":")).encode()).hexdigest()


def source(split):
    plan = checked(PLAN, PLAN_SHA)
    registry = checked(REG / "plan.json", plan["registry_plan_sha256"])
    require(plan["decode"] == DECODE and plan["questions"] == 6101, "Different decode plan")
    name = f"{split}-prompts.jsonl"
    digest = registry["sha256"][name]
    if split == "test":
        require(plan["test_sha256"][name] == digest, "Wrong test registry")
    prompts = rows(REG / name, digest, {"pilot": 400, "test": 6101}[split])
    require(all(r["partition"] == split and r["messages"] and "answer" not in r for r in prompts.values()),
            "Invalid prompt partition")
    return plan, prompts, digest


def local_path(value):
    # Relocate paths in an immutable historical receipt without editing its bytes.
    p = Path(value)
    if "results" in p.parts:
        return ROOT.joinpath(*p.parts[p.parts.index("results"):])
    return p


def checkpoint(path, expected, mode, blocks):
    require(sha(path) == expected, f"Checkpoint mismatch for {mode}")
    obj = torch.load(path, map_location="cpu", mmap=True, weights_only=True)
    require(obj["step"] == 1966 and obj["design"]["mode"] == mode, "Unexpected SFT endpoint")
    state = obj["model"]
    require(all(t.device.type == "cpu" and (not t.is_floating_point() or t.dtype == torch.bfloat16)
                for t in state.values()), "Weight dtype or device mismatch")
    seq = []
    for prefix, n in blocks.items():
        parts = {int(k.split(".")[1]): k.split(".")[2] for k in state
                 if k.startswith(prefix + ".") and k.split(".")[2] in ("self_attn", "linear_attn")}
        require(set(parts) == set(range(n)), f"Invalid {mode} {prefix} topology")
        seq.extend("A" if parts[i] == "self_attn" else "G" for i in range(n))
    require("".join(seq) == ("GGGA" * 8)[:len(seq)], "Unexpected attention positions")
    return dict(mode=mode, sha256=expected, blocks=blocks, full_attention=len([x for x in seq if x == "A"]))


def dynamic(plan, scale):
    cfg = plan["scales"][scale]
    base = Path(os.environ.get(f"SKIPLLM_MODEL_{scale.upper()}", cfg["model"]))
    for key, expected in cfg["config_and_tokenizer_sha256"].items():
        require(sha(base / key) == expected, f"Config or tokenizer changed for {scale}")
    arm = cfg["arms"]["dynamic-online"]
    mode, blocks = {"08b": ("dyn15_24", dict(writer=12, middle=9, tail=3)),
                    "4b": ("dyn20_32", dict(writer=16, middle=12, tail=4))}[scale]
    record = checkpoint(local_path(arm["checkpoint"]), arm["sha256"], mode, blocks)
    return base, dict(**record, locked_tau=arm["threshold"])


def hardtrunc(scale):
    n = {"08b": 18, "4b": 24}[scale]
    mode = f"hardtrunc{n}"
    d = EXT / scale / "sft" / mode
    if not (d / "done.json").is_file():
        require(scale == "4b", "Missing HardTrunc18 training receipt")
        return None
    receipt = json.loads((d / "done.json").read_bytes())
    require(receipt["mode"] == mode and receipt["best_step"] == 1966, "Unexpected baseline selection")
    digest = receipt["best_sha256"]
    if scale == "08b":
        require(digest == "b22f2bd97a30c063ccdd68f087c5258a78d4fb5630da6e5c82b9e8be725e3a7d",
                "HardTrunc18 differs from the scored baseline")
    return checkpoint(d / "best.pt", digest, mode, dict(layers=n))


def emit(name, report):
    require(not torch.cuda.is_initialized(), "Unexpected CUDA context")
    OUT.mkdir(mode=0o700, parents=True, exist_ok=True)
    dest = OUT / f"{name}.json"
    tmp = dest.with_suffix(f".{os.getpid()}.tmp")
    tmp.write_text(json.dumps(dict(plan_sha256=PLAN_SHA, cpu_only=True, **report), indent=2,
                              allow_nan=False) + "\n")
    tmp.replace(dest)
    print(name, report["status"], dest)
