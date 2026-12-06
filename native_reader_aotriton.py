"""Opt-in split attention backward for the tested gfx90a AOTriton runtime."""

import ctypes as ct
from threading import Lock
from unittest.mock import patch

import torch
from torch.nn import functional as F


class Tensor4(ct.Structure):
    _fields_ = [("address", ct.c_void_p), ("sizes", ct.c_uint64 * 4), ("strides", ct.c_uint64 * 4)]


class Tensor2(ct.Structure):
    _fields_ = [("address", ct.c_void_p), ("sizes", ct.c_uint64 * 2), ("strides", ct.c_uint64 * 2)]


def view(tensor):
    cls, sizes = (Tensor4, ct.c_uint64 * 4) if tensor.ndim == 4 else (Tensor2, ct.c_uint64 * 2)
    return ct.byref(cls(tensor.data_ptr(), sizes(*tensor.shape), sizes(*tensor.stride())))


def load_library(path):
    library = ct.CDLL(str(path.resolve()))
    library.causal_split_backward.argtypes = ([ct.POINTER(Tensor4)] * 8 + [ct.POINTER(Tensor2)] * 2
                                             + [ct.c_float, ct.c_void_p])
    library.causal_split_backward.restype = ct.c_int
    return library


def setup_forward(library):
    try:
        forward = library.causal_attention_forward
    except AttributeError as error:
        raise ValueError("Rebuild the AOTriton shim to enable sequence-major output") from error
    forward.argtypes = ([ct.POINTER(Tensor4)] * 4 + [ct.POINTER(Tensor2)]
                        + [ct.c_void_p, ct.c_float, ct.c_void_p])
    forward.restype = ct.c_int


def sequence_attention_output(query):
    _, heads, length, dim = query.shape
    return torch.empty_strided(query.shape, (heads * length * dim, dim, heads * dim, 1),
                               dtype=query.dtype, device=query.device)


def direct_forward(library, q, k, v, scale, *, sequence_output):
    batch, heads, length, _ = q.shape
    output = sequence_attention_output(q) if sequence_output else torch.empty_like(q)
    lse = torch.empty((batch * heads, length), device=q.device, dtype=torch.float32)
    counter = torch.zeros((), device=q.device, dtype=torch.int32)
    result = library.causal_attention_forward(
        *(view(tensor) for tensor in (q, k, v, output, lse)),
        counter.data_ptr(), scale, torch.cuda.current_stream(q.device).cuda_stream,
    )
    if result:
        raise RuntimeError(f"AOTriton causal forward returned HIP {result}")
    return output, lse


def ck_sequence_forward(_library, q, k, v, scale, *, sequence_output):
    from flash_attn.flash_attn_interface import flash_attn_gpu

    ordered = q.transpose(1, 2)
    buffer = torch.empty_like(ordered, memory_format=torch.contiguous_format)
    output, lse, _, _ = flash_attn_gpu.fwd(
        ordered, k.transpose(1, 2), v.transpose(1, 2),
        buffer, None, 0., scale, True, -1, -1, 0., False, None,
    )
    return output.transpose(1, 2), lse.flatten(0, 1)


def split_backward(library, q, k, v, out, dout, lse, scale):
    if dout.stride(-1) != 1:
        dout = dout.contiguous()
    dq, dk, dv = (torch.empty_like(x) for x in (q, k, v))
    lse = lse.reshape(-1, q.size(2))
    delta = torch.empty_like(lse)
    error = library.causal_split_backward(*(view(x) for x in (q, k, v, out, dout, dq, dk, dv, lse, delta)),
                                         scale, torch.cuda.current_stream(q.device).cuda_stream)
    if error:
        raise RuntimeError(f"AOTriton v2 split backward returned HIP {error}")
    return dq, dk, dv


_split_backend_lock = Lock()
_split_backend_ids = {}
_split_backends = []


def use_wave64(q, k, scale, variant):
    if variant is None:
        return False
    from native_reader_wave64_attention import SERIAL_KV_SCHEDULE

    batch = q.size(0)
    return (batch in (SERIAL_KV_SCHEDULE if variant == "wave64-serial-kv" else (32, 48))
            and scale == .125 and q.shape == (batch, 12, 1024, 64) and k.shape == (batch, 3, 1024, 64)
            and (variant != "wave64-serial-kv"
                 or (torch.version.hip and torch.cuda.get_device_properties(q.device).gcnArchName.split(":")[0]
                     == "gfx90a")))


@torch.library.custom_op("diamondhill::aotriton_sequence_output", mutates_args=(), device_types="cuda")
def forward_op(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, scale: float,
               backend: int) -> tuple[torch.Tensor, torch.Tensor]:
    library, variant = _split_backends[backend]
    if variant == "ck-wave64" and use_wave64(q, k, scale, variant):
        return ck_sequence_forward(library, q, k, v, scale, sequence_output=True)
    return direct_forward(library, q, k, v, scale, sequence_output=True)


@forward_op.register_fake
def fake_forward(q, k, v, scale, backend):
    batch, heads, length, _ = q.shape
    return sequence_attention_output(q), q.new_empty((batch * heads, length), dtype=torch.float32)


@torch.library.custom_op("diamondhill::aotriton_split_backward", mutates_args=(), device_types="cuda")
def backward_op(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, out: torch.Tensor,
                grad: torch.Tensor, lse: torch.Tensor, scale: float, backend: int
                ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    library, variant = _split_backends[backend]
    if use_wave64(q, k, scale, variant):
        from native_reader_wave64_attention import packed_backward

        return packed_backward(q, k, v, out, grad, lse, serial_kv=variant == "wave64-serial-kv")
    return split_backward(library, q, k, v, out, grad, lse, scale)


@backward_op.register_fake
def fake_backward(q, k, v, out, grad, lse, scale, backend):
    return torch.empty_like(q), torch.empty_like(k), torch.empty_like(v)


def split_attention_scope(path, *, sequence_output=False, gfx90a_attention=None):
    """Select the split backward and optional output layout for dense causal BF16 attention."""
    if gfx90a_attention is not None and (
        gfx90a_attention not in ("wave64", "ck-wave64", "wave64-serial-kv") or not sequence_output
    ):
        raise ValueError("The gfx90a attention overrides require sequence-major output")
    key = (path.resolve(), sequence_output, gfx90a_attention)
    with _split_backend_lock:
        if key not in _split_backend_ids:
            library = load_library(path)
            if sequence_output:
                setup_forward(library)
            _split_backend_ids[key] = len(_split_backends)
            _split_backends.append((library, gfx90a_attention))
        backend = _split_backend_ids[key]
    original = F.scaled_dot_product_attention

    class SplitAttention(torch.autograd.Function):
        @staticmethod
        def forward(ctx, q, k, v, scale):
            if sequence_output:
                out, lse = forward_op(q, k, v, scale, backend)
            else:
                out, lse, *_ = torch.ops.aten._scaled_dot_product_flash_attention(
                    q, k, v, is_causal=True, scale=scale,
                )
            ctx.save_for_backward(q, k, v, out, lse)
            ctx.scale = scale
            return out

        @staticmethod
        def backward(ctx, grad):
            q, k, v, out, lse = ctx.saved_tensors
            return *backward_op(q, k, v, out, grad, lse, ctx.scale, backend), None

    def attention(q, k, v, attn_mask=None, dropout_p=0., is_causal=False, *, scale=None, enable_gqa=False):
        if (q.is_cuda and q.dtype == torch.bfloat16 and is_causal and attn_mask is None and dropout_p == 0
                and q.dtype == k.dtype == v.dtype and q.device == k.device == v.device
                and q.ndim == k.ndim == v.ndim == 4 and k.shape == v.shape
                and q.size(0) == k.size(0) and q.shape[-2:] == k.shape[-2:] and q.size(-1) == 64
                and q.numel() > 0 and k.numel() > 0
                and q.stride(-1) == k.stride(-1) == v.stride(-1) == 1
                and (q.size(1) == k.size(1) or (enable_gqa and q.size(1) % k.size(1) == 0))):
            return SplitAttention.apply(q, k, v, 0.125 if scale is None else scale)
        return original(q, k, v, attn_mask, dropout_p, is_causal, scale=scale, enable_gqa=enable_gqa)

    return patch.object(F, "scaled_dot_product_attention", attention)
