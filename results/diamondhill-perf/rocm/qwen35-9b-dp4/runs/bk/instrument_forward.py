"""Add paired forward logits to an isolated 4096 production entry."""

from pathlib import Path


def apply(path, replacements):
    path = Path(path)
    source = path.read_text()
    for old, new in replacements:
        if source.count(old) != 1:
            raise ValueError(f"{path}: Expected one copy of {old!r}")
        source = source.replace(old, new)
    compile(source, str(path), "exec")
    path.write_text(source)


apply("qwen_replay_vocab.py", (
    (
        'class _ProjectPairedInputChunk(torch.autograd.Function):\n'
        '    @staticmethod\n'
        '    def forward(ctx, features, weight, path, offset, rows, input_gradients, weight_gradients):',
        'class _ProjectPairedInputChunk(torch.autograd.Function):\n'
        '    @staticmethod\n'
        '    def forward(ctx, features, weight, path, offset, rows, input_gradients, weight_gradients, projected):',
    ),
    (
        '        ctx.weight_gradients = weight_gradients\n        return linear(hidden, weight)',
        '        ctx.weight_gradients = weight_gradients\n'
        '        return linear(hidden, weight) if projected is None else projected',
    ),
    (
        '        return None, None, None, None, None, None, None\n\n\n'
        'def paired_input_replay_vocabulary_projector(weight, features):',
        '''        return None, None, None, None, None, None, None, None


@torch.no_grad()
def _paired_forward_logits(first, second, weight):
    return linear(torch.cat((first, second)), weight).split(first.size(0))


def paired_input_replay_vocabulary_projector(weight, features, *, paired_forward=False):''',
    ),
    (
        '''    weight_proxy = _PublishGradient.apply(weight, weight_gradients)

    def project(path, offset, rows):
        return _ProjectPairedInputChunk.apply(
            feature_proxies[path], weight_proxy, path, offset, rows, input_gradients, weight_gradients,
        )

    return project''',
        '''    weight_proxy = _PublishGradient.apply(weight, weight_gradients)
    pending = None

    def project(path, offset, rows):
        nonlocal pending
        projected = None
        if paired_forward:
            if pending is not None:
                expected, projected = pending
                if expected != (path, offset, rows):
                    raise RuntimeError("Unexpected replay vocabulary projection order")
                pending = None
            else:
                following = (path + 1) % len(feature_proxies)
                following_offset = offset if following else offset + rows
                if following_offset + rows <= feature_proxies[following].size(0):
                    projected, next_logits = _paired_forward_logits(
                        feature_proxies[path].narrow(0, offset, rows),
                        feature_proxies[following].narrow(0, following_offset, rows),
                        weight_proxy,
                    )
                    pending = ((following, following_offset, rows), next_logits)
        return _ProjectPairedInputChunk.apply(
            feature_proxies[path], weight_proxy, path, offset, rows, input_gradients, weight_gradients, projected,
        )

    return project''',
    ),
))

apply("qwen_native_skip_sft.py", (
    (
        '                    weight, (deep_valid, short_valid, inter_valid),',
        '''                    weight, (deep_valid, short_valid, inter_valid),
                    paired_forward=getattr(raw_model, "paired_replay_vocab_forward", False),''',
    ),
    (
        '    raw_model.paired_replay_vocab_input_gradient = a.paired_replay_vocab_input_gradient',
        '''    raw_model.paired_replay_vocab_input_gradient = a.paired_replay_vocab_input_gradient
    raw_model.paired_replay_vocab_forward = os.environ.get("PAIRED_REPLAY_FORWARD") == "1"
    if raw_model.paired_replay_vocab_forward and not a.paired_replay_vocab_input_gradient:
        raise ValueError("Paired replay forward requires paired replay input gradients")''',
    ),
    (
        '        design["paired_replay_vocab_input_gradient"] = True',
        '''        design["paired_replay_vocab_input_gradient"] = True
    if raw_model.paired_replay_vocab_forward:
        design["paired_replay_vocab_forward"] = True''',
    ),
    (
        '    replay_events = []',
        '    replay_events = []\n    replay_forward_events = []',
    ),
    (
        '            head._paired_input_gradient = count("input-pair", head._paired_input_gradient)',
        '''            head._paired_input_gradient = count("input-pair", head._paired_input_gradient)
        if raw_model.paired_replay_vocab_forward:
            head._paired_forward_logits = count("forward-pair", head._paired_forward_logits)''',
    ),
    (
        '                fw_loss_sum, fw_route, fw_st = forward_loss_native_skip(',
        '''                if timed_start is not None:
                    forward_start = torch.cuda.Event(enable_timing=True)
                    forward_stop = torch.cuda.Event(enable_timing=True)
                    forward_start.record()
                fw_loss_sum, fw_route, fw_st = forward_loss_native_skip(''',
    ),
    (
        '                route_term = a.route_weight * fw_route if a.seam_only else fw_route',
        '''                if timed_start is not None:
                    forward_stop.record()
                    replay_forward_events.append((step, micro, forward_start, forward_stop))
                route_term = a.route_weight * fw_route if a.seam_only else fw_route''',
    ),
    (
        '        write_json(a.out / f"benchmark-replay-rank-{rank}.json", [',
        '''        write_json(a.out / f"benchmark-forward-rank-{rank}.json", [
            dict(step=s, microbatch=m, forward_ms=start.elapsed_time(stop))
            for s, m, start, stop in replay_forward_events
        ])
        write_json(a.out / f"benchmark-replay-rank-{rank}.json", [''',
    ),
))
