"""Validate and time fusing query RoPE backward into the gfx90a dQ store."""

import argparse
import json
import sys
from pathlib import Path

import torch

from native_reader_aotriton import direct_forward, load_library, setup_forward
from native_reader_rope_attention import query_rope_scope, rotated_query
from native_reader_wave64_attention import packed_backward


def install(library, forward=direct_forward, gradient=packed_backward, **options):
    query_rope_scope(library, forward, gradient, **options).start()


def operator_run(library, batch):
    from gemm_probe import time_operator

    def random(heads):
        return torch.randn(batch, 1024, heads, 64, dtype=torch.bfloat16, device="cuda").transpose(1, 2)

    q = random(12).requires_grad_()
    phase = torch.arange(1024, device="cuda", dtype=torch.float32)[:, None] * (
        10000 ** (-torch.arange(0, 64, 2, device="cuda", dtype=torch.float32) / 64))
    c, s = phase.cos(), phase.sin()
    projected = torch.compile(rotated_query, fullgraph=True, dynamic=False)(q, c, s)
    k = random(3).contiguous()
    v = random(3)
    dy = random(12)
    out, lse = direct_forward(library, projected.detach(), k, v, .125, sequence_output=True)

    def reference():
        dq, dk, dv = packed_backward(projected.detach(), k, v, out, dy, lse, serial_kv=True)
        unrotated, = torch.autograd.grad(projected, q, dq, retain_graph=True)
        direct_q = unrotated.transpose(1, 2).contiguous().transpose(1, 2)
        return direct_q, dk, dv

    def fused():
        return packed_backward(projected.detach(), k, v, out, dy, lse, serial_kv=True, query_rope=phase_bf16)

    phase_bf16 = c.to(q.dtype), s.to(q.dtype)
    expected = reference()
    actual = fused()
    errors = [float((before.float() - after.float()).abs().max()) for before, after in zip(expected, actual)]
    exact = [torch.equal(before.view(torch.int16), after.view(torch.int16))
             for before, after in zip(expected, actual)]
    return dict(batch=batch, bitwise=exact, max_abs=errors,
                reference_us=time_operator(reference), fused_us=time_operator(fused))


def block_run(path, library, round_phase, first_fma):
    import native_reader_aotriton as aotriton
    import native_reader_wave64_attention as wave64
    from native_reader_model import ReaderLM, Shape
    from native_reader_wave64_swiglu import activate

    shape = Shape(max_seq=1024, layers=2, split=1, ffn_hidden=2048)
    model = ReaderLM(shape, shared=True).cuda()
    model.init_weights()
    layer = model.blocks[0]
    layer.ffn_activation = activate
    hidden = torch.randn(32, 1024, 768, dtype=torch.bfloat16, device="cuda").requires_grad_()
    grad = torch.randn_like(hidden) * .01
    captured, backward_inputs, backward_outputs = [], [], []

    def record(*args, **options):
        _, q, k, v, _ = args
        result = direct_forward(*args, **options)
        captured.append(tuple(tensor.detach().clone() for tensor in (q, k, v, *result)))
        return result

    def record_backward(*args, **options):
        result = packed_backward(*args, **options)
        backward_inputs.append(tuple(tensor.detach().clone() for tensor in args))
        backward_outputs.append(tuple(tensor.detach().clone() for tensor in result))
        return result

    def invoke(function):
        compiled = torch.compile(function, fullgraph=True, dynamic=False, options={"triton.cudagraphs": False})
        with torch.autocast("cuda", dtype=torch.bfloat16):
            result = compiled(hidden)
        gradients = torch.autograd.grad(result, (hidden, *layer.parameters()), grad)
        return result.detach(), gradients

    def baseline(x):
        norm = layer.attn_norm(x)
        k, v = model.memory(layer.kv, norm, model.cos, model.sin, None, 0, 0)
        return layer(x, norm, k, v, model.cos, model.sin, 12, 64, True)

    aotriton.direct_forward = record
    wave64.packed_backward = record_backward
    with aotriton.split_attention_scope(path, sequence_output=True, gfx90a_attention="wave64-serial-kv"):
        reference, reference_grads = invoke(baseline)
    install(library, forward=record, gradient=record_backward, round_phase=round_phase, first_fma=first_fma)

    def experimental(x):
        return baseline(x)

    output, gradients = invoke(experimental)
    errors = {}
    for name, a, b in zip(("q", "k", "v", "attention", "lse"), *captured[-2:], strict=True):
        errors[name] = dict(equal=torch.equal(a, b), max_abs=float((a.float() - b.float()).abs().max()),
                            strides=[list(a.stride()), list(b.stride())])
    dtype = torch.bfloat16 if round_phase else torch.float32
    c = model.cos.to(dtype).float()
    s = model.sin.to(dtype).float()
    first, second = backward_outputs[0][0].float().chunk(2, dim=-1)
    dq_reference = torch.cat((second * s + first * c, second * c - first * s), dim=-1).to(torch.bfloat16)
    exact_dq = torch.equal(dq_reference, backward_outputs[1][0])
    return dict(attention=errors, block_output_equal=torch.equal(reference, output),
                gradients={name: dict(equal=torch.equal(a, b), max_abs=float((a.float() - b.float()).abs().max()))
                           for (name, _), a, b in zip((("hidden", hidden), *layer.named_parameters()),
                                                      reference_grads, gradients, strict=True)},
                attention_backward_inputs_equal=[torch.equal(a, b) for a, b in zip(*backward_inputs, strict=True)],
                explicit_unrotated_dq_equal=exact_dq)


def compare_layers(path, library, data, cache_phase):
    import hashlib

    import native_reader_aotriton as aotriton
    from native_reader_model import Shape
    from native_reader_web_train import PackedRows, WebReader

    dataset = PackedRows(data)
    shape = Shape(vocab=dataset.vocab, max_seq=1024, ffn_hidden=2048)
    with torch.device("cpu"):
        model = WebReader(shape, dynamic=True, compile_projections=True, wave64_swiglu=True)
        model.init_weights()
    model.cuda()
    indices = {id(block): index for index, block in enumerate(model.blocks)}
    inputs = torch.as_tensor(dataset.rows(0, 48).astype("int64"), device="cuda")[:, :-1].contiguous()
    original_writer, original_reader = model.compiled_writer, model.compiled_reader
    first_tensors = None

    def digest(tensor):
        values = tensor.detach().contiguous().view(torch.int16).cpu().numpy()
        return hashlib.sha256(values).hexdigest()

    def inspect_attention(shim, q, k, v, scale, **options):
        nonlocal first_tensors
        result = direct_forward(shim, q, k, v, scale, **options)
        if first_tensors is None:
            first_tensors = {name: dict(sha256=digest(tensor), stride=list(tensor.stride()))
                             for name, tensor in zip(("query", "key", "value", "output", "logsumexp"),
                                                     (q, k, v, *result), strict=True)}
        return result

    def checksums():
        hashes = []

        def recorded(function):
            def capture(block, *args):
                result = function(block, *args)
                hashes.append(dict(layer=indices[id(block)], sha256=digest(result)))
                return result

            return capture

        model.compiled_writer = recorded(original_writer)
        model.compiled_reader = recorded(original_reader)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            model.hidden_paths(inputs, dual=True)
        return hashes

    aotriton.direct_forward = inspect_attention
    with aotriton.split_attention_scope(path, sequence_output=True, gfx90a_attention="wave64-serial-kv"):
        before = checksums()
    before_attention, first_tensors = first_tensors, None
    if cache_phase:
        model.cos, model.sin = model.cos.bfloat16(), model.sin.bfloat16()
    install(library, forward=inspect_attention, round_phase=False, first_fma=True)
    after = checksums()
    different = [i for i, (a, b) in enumerate(zip(before, after, strict=True)) if a != b]
    return dict(first_different_call=different[0] if different else None,
                first_attention=dict(baseline=before_attention, fused=first_tensors),
                differing_calls=different, baseline=before, fused=after)


def main():
    parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    parser.add_argument("--probe-rope-library", type=Path, required=True)
    parser.add_argument("--probe-rope-operators", type=Path)
    parser.add_argument("--probe-rope-block", type=Path)
    parser.add_argument("--probe-rope-layer-checksums", type=Path)
    parser.add_argument("--probe-rope-data", type=Path)
    parser.add_argument("--probe-rope-table", type=Path)
    parser.add_argument("--probe-rope-cache-phase", action="store_true")
    parser.add_argument("--probe-rope-fp32-phase", action="store_true")
    parser.add_argument("--probe-rope-first-fma", action="store_true")
    args, other = parser.parse_known_args()
    if torch.cuda.device_count() != 1 or not torch.version.hip:
        parser.error("Select one gfx90a GCD")
    library = load_library(args.probe_rope_library)
    setup_forward(library)
    if args.probe_rope_table:
        from torch.cuda import tunable

        tunable.enable(True)
        tunable.tuning_enable(False)
        tunable.set_filename("/dev/null")
        if not tunable.read_file(str(args.probe_rope_table)):
            raise RuntimeError(f"Unable to load {args.probe_rope_table}")
    if args.probe_rope_layer_checksums:
        if args.probe_rope_data is None:
            parser.error("Layer checksums require the FineWeb fixture")
        torch.manual_seed(379)
        torch.set_num_threads(1)
        report = compare_layers(args.probe_rope_library, library, args.probe_rope_data, args.probe_rope_cache_phase)
        args.probe_rope_layer_checksums.write_text(json.dumps(report, indent=2) + "\n")
        print(json.dumps({key: report[key] for key in ("first_different_call", "differing_calls")}), flush=True)
        return
    if args.probe_rope_block:
        torch.manual_seed(379)
        torch.set_num_threads(1)
        report = block_run(args.probe_rope_library, library, not args.probe_rope_fp32_phase,
                           args.probe_rope_first_fma)
        args.probe_rope_block.write_text(json.dumps(report, indent=2) + "\n")
        print(json.dumps(report), flush=True)
        return
    if args.probe_rope_operators:
        torch.manual_seed(379)
        torch.set_num_threads(1)
        rows = [operator_run(library, batch) for batch in (32, 48)]
        args.probe_rope_operators.write_text(json.dumps(rows, indent=2) + "\n")
        print(json.dumps(rows), flush=True)
        return
    if "--benchmark" not in other or "--compile-projections" not in other:
        parser.error("The RoPE training probe requires a compiled ROCm benchmark")
    install(library, round_phase=not args.probe_rope_fp32_phase, first_fma=args.probe_rope_first_fma,
            use_during_evaluation=not args.probe_rope_cache_phase)
    import ddp_probe
    if args.probe_rope_cache_phase:
        model_type = ddp_probe.trainer.WebReader
        original_init = model_type.__init__
        original_hidden_paths = model_type.hidden_paths

        def init(self, *args, **kwargs):
            original_init(self, *args, **kwargs)
            self.register_buffer("rope_cos_bf16", self.cos.bfloat16(), persistent=False)
            self.register_buffer("rope_sin_bf16", self.sin.bfloat16(), persistent=False)

        def hidden_paths(self, ids, dual):
            if not torch.is_grad_enabled():
                return original_hidden_paths(self, ids, dual)
            original_phases = self.cos, self.sin
            self.cos, self.sin = self.rope_cos_bf16, self.rope_sin_bf16
            try:
                return original_hidden_paths(self, ids, dual)
            finally:
                self.cos, self.sin = original_phases

        model_type.__init__ = init
        model_type.hidden_paths = hidden_paths

    sys.argv = [sys.argv[0], *other]
    ddp_probe.main()


if __name__ == "__main__":
    main()
