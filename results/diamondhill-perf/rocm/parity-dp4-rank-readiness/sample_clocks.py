import json
import signal
import subprocess
import sys
import time
from pathlib import Path


smi_devices = sys.argv[2:] or ["0", "1", "4", "5"]
curve = Path(sys.argv[1]).with_name("curve.jsonl")
stop = False


def stop_after_sample(signum, frame):
    global stop
    stop = True


signal.signal(signal.SIGTERM, stop_after_sample)
with open(sys.argv[1], "x", buffering=1) as stream:
    while not stop:
        sample = subprocess.check_output(["amd-smi", "metric", "-g", *smi_devices, "-c", "-p", "-t", "--json"])
        devices = json.loads(sample)["gpu_data"]
        completed = None
        if curve.exists():
            lines = curve.read_text().splitlines()
            if lines:
                completed = json.loads(lines[-1])["step"]
        print(json.dumps({"monotonic_raw_ns": time.clock_gettime_ns(time.CLOCK_MONOTONIC_RAW),
                          "completed_step": completed, "devices": [
            {"smi": gpu["gpu"], "gfx_mhz": gpu["clock"]["gfx_0"]["clk"]["value"],
             "mem_mhz": gpu["clock"]["mem_0"]["clk"]["value"], "power_w": gpu["power"]["socket_power"]["value"],
             "hotspot_c": gpu["temperature"]["hotspot"]["value"], "throttle": gpu["power"]["throttle_status"]}
            for gpu in devices]}), file=stream)
        time.sleep(2.0)
