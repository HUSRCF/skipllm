"""Select the two 379 anchors on dev, score held-out reports, and time the locked choices."""

import fcntl
import json
import os
import subprocess
import sys
import time
from pathlib import Path


ROOT = Path(__file__).resolve().parent
REPO = ROOT.parents[3]
sys.path.insert(0, str(REPO))
from native_reader_capacity_timing import lock_cut
from native_reader_pointer import write_json


def run(script, gpu, *args):
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu), OMP_NUM_THREADS="1")
    subprocess.run([sys.executable, "-u", str(REPO / script), *map(str, args)], cwd=REPO, env=env, check=True)


def wait_for(predicate, seconds, purpose):
    limit = time.monotonic() + seconds
    while not predicate():
        if time.monotonic() > limit:
            raise TimeoutError(purpose)
        time.sleep(5)


def idle(gpu):
    response = subprocess.check_output(["nvidia-smi", "-i", str(gpu), "--query-gpu=memory.used,utilization.gpu",
                                        "--format=csv,noheader,nounits"], text=True)
    memory, usage = map(int, response.split(","))
    return memory <= 128 and usage == 0


def main():
    seed = ROOT.parent / "d192-n40000-s379"
    old = json.loads((seed / "report-diagnostics/mixrep-scratch-final-heldout.json").read_text())
    fixed26 = REPO / old["static"]["fixed26"]["pick"]
    selections = {}
    for variant in ("copy-exit0.25", "role0.1"):
        directory = seed / f"report-dynamic-fmt-mixrep-h18-{variant}"
        runs = [directory / f"dynamic-from-e1040-lr{lr}-s12000-srcsplit-graph" for lr in ("3e-05", "0.0001")]
        wait_for(lambda: all((run / "selector-ce-gain/report.json").is_file() for run in runs), 1800,
                 f"Missing development selectors for {variant}")
        candidates = []
        for lr, path in zip(("3e-5", "1e-4"), runs):
            done = json.loads((path / "done.json").read_text())
            selector = json.loads((path / "selector-ce-gain/report.json").read_text())
            if not done["dev_only"] or any(key.startswith("test/") for key in selector):
                raise ValueError(f"Expected development-only candidate {path}")
            cut = lock_cut(path, 0.78, selector_dir="selector-ce-gain")
            candidates.append({"lr": lr, "path": str(path), **cut})
        chosen = max(candidates, key=lambda row: (row["meets_floor"], row["dev_exact"]))
        fixed36 = seed / f"ffn1-split-fmt-mixrep-h18-{variant}" / "full36/e1040.safetensors"
        selections[variant] = {"candidates": candidates, "chosen": chosen, "fixed26": str(fixed26),
                               "fixed36": str(fixed36)}
        write_json(ROOT / "379-dev-selection.json", selections)
        print(variant, "dev-locked choice", chosen, flush=True)
        test = ROOT / f"379-{variant}-final-heldout.json"
        if not test.exists():
            run("native_reader_capacity_mixrep_final.py", 7, "--seed", 379, "--recipe36", "split",
                "--fixed26", fixed26, "--fixed36", fixed36, "--dynamic", chosen["path"], "--out", test)

    hold = ROOT.parents[1] / "web250m/hold-static"
    hold.touch(exist_ok=False)
    try:
        wait_for(lambda: idle(7), 600, "GPU 7 did not clear for the interleaved timings")
        for variant, selection in selections.items():
            target = ROOT / f"379-{variant}-timing-b1-4090.json"
            if not target.exists():
                run("native_reader_capacity_timing.py", 7, "narrow", "--fixed26", selection["fixed26"],
                    "--fixed36", selection["fixed36"], "--dynamic", selection["chosen"]["path"],
                    "--selector-target", "ce-gain", "--entities", 40000, "--seed", 379,
                    "--split", "dev", "--cases", 32, "--repeats", 2, "--out", target)
    finally:
        hold.unlink()
    write_json(ROOT / "finalize-done.json", {"seed": 379, "variants": list(selections), "timing_gpu": 7})


if __name__ == "__main__":
    with (ROOT / "finalize.lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        main()
