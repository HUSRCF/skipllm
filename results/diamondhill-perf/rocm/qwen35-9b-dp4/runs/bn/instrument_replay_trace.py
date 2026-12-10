"""Trace one warmed update's two rank-zero replay microbatches."""

from pathlib import Path


path = Path("qwen_native_skip_sft.py")
source = path.read_text()


def replace(old, new):
    global source
    assert source.count(old) == 1, old
    source = source.replace(old, new)


replace(
    "    timed_start = None\n",
    """    timed_start = None
    replay_profiler = None
    if rank == 0:
        import ctypes

        replay_profiler = ctypes.CDLL("/opt/rocm/core-10.1/lib/librocprofiler-sdk-roctx.so.1")
        replay_profiler.roctxRangePushA.argtypes = [ctypes.c_char_p]
        replay_profiler.roctxProfilerResume.argtypes = [ctypes.c_uint64]
        replay_profiler.roctxProfilerPause.argtypes = [ctypes.c_uint64]
""",
)
replace(
    "                fw_loss_sum, fw_route, fw_st = forward_loss_native_skip(",
    """                focused = replay_profiler is not None and step == 3
                if focused:
                    torch.cuda.synchronize()
                    replay_profiler.roctxProfilerResume(0)
                    replay_profiler.roctxRangePushA(f"replay-{micro}-forward".encode())
                fw_loss_sum, fw_route, fw_st = forward_loss_native_skip(""",
)
replace(
    "                (loss / replay_count if replay_count > 1 else loss).backward()",
    """                if focused:
                    torch.cuda.synchronize()
                    replay_profiler.roctxRangePop()
                    replay_profiler.roctxRangePushA(f"replay-{micro}-backward".encode())
                (loss / replay_count if replay_count > 1 else loss).backward()
                if focused:
                    torch.cuda.synchronize()
                    replay_profiler.roctxRangePop()
                    replay_profiler.roctxProfilerPause(0)""",
)
compile(source, str(path), "exec")
path.write_text(source)
