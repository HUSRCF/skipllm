"""Use the checked convolution forward in a copy of the 9B trainer."""

from pathlib import Path

import instrument_benchmark


path = Path("qwen_native_skip_sft.py")
source = path.read_text()


def replace(old, new):
    global source
    assert source.count(old) == 1, old
    source = source.replace(old, new)


replace(
    '    raw_model.checkpoint_vocab = a.vocab_checkpoint',
    '''    fused_conv = os.environ.get("FUSED_CONV_FORWARD") == "1"
    conv_counts = {}
    if fused_conv:
        from conv_int_round import convolution
        from native_reader_qwen35_pilot import StockForwardFlaBackward

        if not (a.fused_9b_sft and a.fla_conv_backward):
            raise ValueError("Four-tap convolution probe requires the BF16 9B fast path and FLA backward")
        stock = StockForwardFlaBackward.forward

        def conv_forward(ctx, x, weight, bias):
            if (raw_model.training and bias is None and x.dtype == weight.dtype == torch.bfloat16
                    and x.ndim == 3 and x.shape[0] == 1 and x.shape[1] == 8192 and x.shape[2] >= 1024
                    and weight.shape == (8192, 4) and weight.is_contiguous()):
                ctx.save_for_backward(x, weight, bias)
                length = x.size(2)
                conv_counts[length] = conv_counts.get(length, 0) + 1
                return convolution(x, weight, (64, 64, 4), via_fp32=True)
            return stock(ctx, x, weight, bias)

        StockForwardFlaBackward.forward = staticmethod(conv_forward)
    raw_model.checkpoint_vocab = a.vocab_checkpoint''',
)
replace(
    '        design["fused_9b_sft"] = True',
    '''        design["fused_9b_sft"] = True
    if fused_conv:
        design["probe_fused_conv_forward"] = True''',
)
replace(
    '            timed_start = time.monotonic()',
    '''            conv_counts.clear()
            timed_start = time.monotonic()''',
)
replace(
    '        write_json(a.out / f"benchmark-replay-rank-{rank}.json", [',
    '''        if fused_conv:
            write_json(a.out / f"benchmark-conv-rank-{rank}.json", conv_counts)
        write_json(a.out / f"benchmark-replay-rank-{rank}.json", [''',
)
compile(source, str(path), "exec")
path.write_text(source)
