"""Compare ROCm batched DMA with individual pinned FP32 state copies."""

import ctypes
import os

from qwen_tiled_adamw import PipelinedTiledGPUAdamW


class BatchedCopyAdamW(PipelinedTiledGPUAdamW):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        runtime = ctypes.CDLL(os.environ.get("SKIPLLM_HIP_RUNTIME", "/opt/rocm/lib/libamdhip64.so"))
        self.copy_batch = runtime.hipMemcpyBatchAsync
        self.copy_batch.argtypes = (
            ctypes.POINTER(ctypes.c_void_p), ctypes.POINTER(ctypes.c_void_p),
            ctypes.POINTER(ctypes.c_size_t), ctypes.c_size_t, ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_size_t), ctypes.c_size_t,
            ctypes.POINTER(ctypes.c_size_t), ctypes.c_void_p,
        )
        self.copy_batch.restype = ctypes.c_int
        capacity = len(self.state_names)
        self.destinations = (ctypes.c_void_p * capacity)()
        self.sources = (ctypes.c_void_p * capacity)()
        self.sizes = (ctypes.c_size_t * capacity)()
        self.failed_at = ctypes.c_size_t()
        self.use_batch_copy = True
        self.batch_copy_calls = 0

    def _copy_offloaded_tiles(self, destinations, sources, offloaded, stream):
        if not self.use_batch_copy or len(offloaded) == 1:
            return super()._copy_offloaded_tiles(destinations, sources, offloaded, stream)
        for slot, index in enumerate(offloaded):
            self.destinations[slot] = destinations[index].data_ptr()
            self.sources[slot] = sources[index].data_ptr()
            self.sizes[slot] = sources[index].nbytes
        code = self.copy_batch(
            self.destinations, self.sources, self.sizes, len(offloaded), None, None, 0,
            ctypes.byref(self.failed_at), stream.cuda_stream,
        )
        if code:
            raise RuntimeError(f"hipMemcpyBatchAsync failed with status {code} at copy {self.failed_at.value}")
        self.batch_copy_calls += 1


class DirectCopyAdamW(BatchedCopyAdamW):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        runtime = ctypes.CDLL(os.environ.get("SKIPLLM_HIP_RUNTIME", "/opt/rocm/lib/libamdhip64.so"))
        self.copy_one = runtime.hipMemcpyAsync
        self.copy_one.argtypes = ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int, ctypes.c_void_p
        self.copy_one.restype = ctypes.c_int

    def _copy_offloaded_tiles(self, destinations, sources, offloaded, stream):
        if not self.use_batch_copy:
            return PipelinedTiledGPUAdamW._copy_offloaded_tiles(destinations, sources, offloaded, stream)
        kind = 1 if destinations[offloaded[0]].is_cuda else 2
        handle = stream.cuda_stream
        for index in offloaded:
            dst, src = destinations[index], sources[index]
            code = self.copy_one(dst.data_ptr(), src.data_ptr(), src.nbytes, kind, handle)
            if code:
                raise RuntimeError(f"hipMemcpyAsync failed with status {code}")
            self.batch_copy_calls += 1
