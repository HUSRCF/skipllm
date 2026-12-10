"""Inspect local GPU occupancy before reserving a card for measurement."""

import fcntl
import json
import os
import subprocess
import tempfile
import time
import xml.etree.ElementTree as ET
from pathlib import Path


TIMING_GPU_ENV = "SKIPLLM_TIMING_GPU"
TIMING_GPU_BUSY = 75


class TimingGPUOccupied(RuntimeError):
    pass


def gpu_uuids(devices):
    output = subprocess.check_output(["nvidia-smi", "--query-gpu=index,uuid", "--format=csv,noheader"],
                                     text=True, timeout=15)
    mapping = dict(line.split(", ", 1) for line in output.splitlines())
    return tuple(mapping.get(str(device), str(device)) for device in devices)


def snapshot(uuids):
    output = subprocess.check_output(["nvidia-smi", "-i", ",".join(uuids), "-q", "-x"], text=True, timeout=15)
    cards = {}
    for card in ET.fromstring(output).findall("gpu"):
        uuid = card.findtext("uuid")
        memory = card.findtext("fb_memory_usage/used", "N/A").split()[0]
        utilization = card.findtext("utilization/gpu_util", "N/A").split()[0]
        cards[uuid] = {"name": card.findtext("product_name"),
                       "memory_mib": int(memory) if memory.isdecimal() else None,
                       "utilization": int(utilization) if utilization.isdecimal() else None,
                       "pids": sorted({int(node.text) for node in card.findall("processes/process_info/pid")})}
    if cards.keys() != set(uuids):
        raise RuntimeError(f"nvidia-smi did not return all requested GPUs: {uuids}")
    return cards


def is_idle(card):
    return (not card["pids"] and card["memory_mib"] is not None
            and card["memory_mib"] < 128 and card["utilization"] == 0)


def reserve_idle(uuids):
    cards = snapshot(uuids)
    for uuid in uuids:
        card = cards[uuid]
        if not is_idle(card) or "4090" not in card["name"]:
            continue
        lease = (Path(tempfile.gettempdir()) / f"skipllm-{os.getuid()}-{uuid}.lock").open("a")
        try:
            fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
            if is_idle(snapshot((uuid,))[uuid]):
                return uuid, lease
        except BlockingIOError:
            pass
        except BaseException:
            lease.close()
            raise
        lease.close()
    return None


def amd_smi(command):
    output = subprocess.check_output(["amd-smi", command, "--json"], text=True, timeout=15)
    return json.loads(output)


def rocm_gpu_cards(devices):
    output = subprocess.check_output(["rocm-smi", "--showbus", "--json"], text=True, timeout=15)
    buses = json.loads(output)
    by_bus = {gpu["bdf"].lower(): gpu for gpu in amd_smi("list")}
    try:
        cards = tuple(by_bus[buses[f"card{index}"]["PCI Bus"].lower()] for index in devices)
    except KeyError as error:
        raise RuntimeError(f"Could not map requested HIP devices through PCI BDF: {devices}") from error
    if len({card["uuid"] for card in cards}) != len(cards):
        raise ValueError(f"Requested HIP devices must map to distinct GPU UUIDs: {devices}")
    return cards


def rocm_gpu_uuids(devices):
    return tuple(card["uuid"] for card in rocm_gpu_cards(devices))


def reserve_idle_rocm(index, uuid):
    lease = (Path(tempfile.gettempdir()) / f"skipllm-{os.getuid()}-{uuid}.lock").open("a")
    try:
        fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
        processes = {gpu["gpu"]: gpu["process_list"] for gpu in amd_smi("process")}
        if all(p.get("process_info") == "No running processes detected" for p in processes[index]):
            return uuid, lease
    except BlockingIOError:
        pass
    except BaseException:
        lease.close()
        raise
    lease.close()
    return None


def check_timing_gpu():
    uuid = os.environ.get(TIMING_GPU_ENV)
    if uuid:
        foreign = set(snapshot((uuid,))[uuid]["pids"]) - {os.getpid()}
        if foreign:
            raise TimingGPUOccupied(f"Foreign PIDs on timing card {uuid}: {sorted(foreign)}")


def run_on_idle_4090(command, devices, env, *, queue_seconds, run_seconds, ready=lambda: True):
    uuids = gpu_uuids(devices)
    deadline = time.monotonic() + queue_seconds
    while time.monotonic() < deadline:
        reservation = reserve_idle(uuids) if ready() else None
        if reservation is not None:
            uuid, lease = reservation
            with lease:
                if ready():
                    print(f"Starting interleaved evaluation on {uuid} with zero GPU PIDs", flush=True)
                    launch_env = {**env, "CUDA_VISIBLE_DEVICES": uuid, TIMING_GPU_ENV: uuid}
                    result = subprocess.run(command, env=launch_env, timeout=run_seconds)
                    if result.returncode != TIMING_GPU_BUSY:
                        result.check_returncode()
                        return uuid
                    print(f"Discarding timing on {uuid} after a foreign process appeared", flush=True)
        time.sleep(10)
    raise TimeoutError("No clean 4090 became available for interleaved timing")
