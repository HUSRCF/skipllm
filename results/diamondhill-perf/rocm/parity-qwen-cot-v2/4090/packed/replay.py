import json, os, subprocess, sys, time
from pathlib import Path
from threading import Event, Thread
from native_reader_gpu_availability import gpu_uuids, reserve_idle, snapshot

root = Path(os.environ["COT_4090_RUN_DIR"])
reservation = reserve_idle(gpu_uuids((5, 7)))
if reservation is None:
    raise RuntimeError("No idle 4090 is available")
uuid, lease = reservation
with lease:
    env = {**os.environ, "CUDA_VISIBLE_DEVICES": uuid}
    for batch, accumulate, chunk in ((8, 12, 1024),):
        out = root / f"pack-writer-b{batch}-x{accumulate}"
        out.mkdir(exist_ok=False)
        cmd = [sys.executable, "-u", "-m", "native_reader_qwen35_pilot",
               "--arm", "dynamic", "--model", "/data/zhuoxu/models/qwen3.5/Qwen3.5-0.8B",
               "--data", "/tmp/qwen-cot-gfx90a-matched.QgpQdM/cache",
               "--out", str(out),
               "--init-weights", "/data/zhuoxu/models/qwen3.5/reader-scale-mi250-61440/dynamic.pt",
               "--steps", "24", "--seconds", "360", "--batch", str(batch), "--accumulate", str(accumulate),
               "--dev-rows", "8", "--deep-warmup", "0", "--short-ramp", "1", "--log-every", "1",
               "--fla-conv", "--compile-writer", "--compile-reader", "--cached-pack-reader", "--cached-pack-writer",
               "--cached-trim-multiple", "128", "--cached-loss-group-rows", "8", "--cached-align-epoch-updates",
               "--cached-merge-vocab", "--chunk", str(chunk)]
        with out.joinpath("run.log").open("w") as run_log:
            job = subprocess.Popen(cmd, env=env, stdout=run_log, stderr=subprocess.STDOUT)
            out.joinpath("launch.json").write_text(json.dumps({"uuid": uuid, "pid": job.pid, "argv": cmd}, indent=2))
            done = Event()
            def monitor():
                with out.joinpath("occupancy.jsonl").open("w") as f:
                    while not done.is_set():
                        card = snapshot((uuid,))[uuid]
                        print(json.dumps({"time": time.time(), **card}), file=f, flush=True)
                        if set(card["pids"]) - {job.pid}:
                            job.terminate()
                            return
                        done.wait(1.)
            thread = Thread(target=monitor)
            thread.start()
            try:
                code = job.wait(timeout=380)
            except subprocess.TimeoutExpired:
                job.terminate()
                job.wait(timeout=12)
                raise
            finally:
                done.set()
                thread.join()
            out.joinpath("exit.json").write_text(json.dumps({"returncode": code}))
