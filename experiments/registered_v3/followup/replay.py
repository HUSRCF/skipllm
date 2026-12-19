"""Record one pilot trajectory with the existing NativeSkipLM. No device allocation or launcher."""
import torch


@torch.inference_mode()
def replay_trial(model, prompt_ids, historical):
    """Caller supplies the original inference context, backend and tokenized prompt.

    Force only the archived decisions. Never force generated tokens. A non-None
    threshold makes NativeSkipLM report the actual joint router score even when
    force_deep selects the path. The historical pilot must match token for token.
    """
    if model.training or prompt_ids.ndim != 2 or prompt_ids.shape[0] != 1:
        raise ValueError("Expected one prompt in evaluation mode")
    cache = model.make_cache()
    scores = []
    logits = model.prefill_and_first_token(prompt_ids, cache)
    token = logits[:, -1].argmax(-1, keepdim=True)
    tokens = [token.item()]
    for pos, bit in enumerate(historical["decode_routes"], prompt_ids.shape[1]):
        logits, deep, score = model.decode_step(token, cache, pos, threshold=0.0, force_deep=bool(bit))
        if deep != bool(bit):
            raise ValueError("Forced path mismatch")
        token = logits[:, -1].argmax(-1, keepdim=True)
        tokens.append(token.item())
        scores.append(score)
    if tokens != historical["token_ids"]:
        raise ValueError("Pilot token mismatch")
    return dict(id=historical["id"], token_ids=tokens, writer_scores=scores)
