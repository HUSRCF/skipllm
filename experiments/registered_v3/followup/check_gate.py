"""Exercise strict inequality, ID pairing, missing scores, and stale replay rejection."""
import unittest
from common import ROOT
from replay import replay_trial
from d32 import recover


class GateTest(unittest.TestCase):
    def setUp(self):
        self.pilot = {"a": dict(token_ids=[1, 2, 3], decode_routes=[0, 1]),
                      "b": dict(token_ids=[9, 2], decode_routes=[0])}
        self.identity = {"checkpoint_sha256": "synthetic"}
        self.receipt = {"identity": self.identity, "trials": [
            dict(id="b", token_ids=[9, 2], writer_scores=[0.5]),
            dict(id="a", token_ids=[1, 2, 3], writer_scores=[1.0, 1.5])]}

    def test_record(self):
        # An actual small 24-layer model verifies the forced-path score API.
        import sys
        import torch
        from transformers.models.qwen3_5.configuration_qwen3_5 import Qwen3_5TextConfig
        from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5TextModel
        sys.path.insert(0, str(ROOT))
        from qwen_native_skip import NativeSkipLM
        torch.manual_seed(719)
        torch.set_num_threads(1)
        cfg = Qwen3_5TextConfig(
            num_hidden_layers=24, vocab_size=128, hidden_size=64, intermediate_size=112,
            head_dim=32, num_attention_heads=2, num_key_value_heads=1, linear_key_head_dim=16,
            linear_value_head_dim=16, linear_num_key_heads=2, linear_num_value_heads=4,
            rope_parameters=dict(rope_type="default", rope_theta=1000000.,
                                 partial_rotary_factor=.25, mrope_section=[2, 1, 1]))
        cfg._attn_implementation = "sdpa"
        m = NativeSkipLM(Qwen3_5TextModel(cfg), "dyn15_24").eval()
        x = torch.tensor([[1, 2, 3, 4]])
        cache = m.make_cache()
        t = m.prefill_and_first_token(x, cache)[:, -1].argmax(-1, keepdim=True)
        ids, scores, routes = [t.item()], [], []
        for step in range(8):
            logits, deep, score = m.decode_step(t, cache, x.size(1)+step, threshold=0.)
            t = logits[:, -1].argmax(-1, keepdim=True)
            scores.append(score)
            routes.append(int(deep))
            ids.append(t.item())
        trial = replay_trial(m, x, dict(id="tiny", token_ids=ids, decode_routes=routes))
        self.assertEqual(trial["writer_scores"], scores)
        self.assertTrue(any(score != 0.0 for score in scores))
        self.assertFalse(torch.cuda.is_initialized())

    def test_threshold(self):
        r = recover(self.pilot, self.receipt, self.identity)
        self.assertEqual(r, dict(lower_inclusive=1.0, upper_exclusive=1.5, equivalent_pilot_tau=1.0))

    def test_no_threshold(self):
        for values in ([1.5, 1.5], [2, 1.5], [1.0], [float("nan"), 1.5]):
            self.receipt["trials"][1]["writer_scores"] = values
            with self.assertRaises(ValueError):
                recover(self.pilot, self.receipt, self.identity)

    def test_wrong_output_or_identity(self):
        with self.assertRaises(ValueError):
            recover(self.pilot, self.receipt, {})
        self.receipt["trials"][0]["token_ids"][1] = 4
        with self.assertRaises(ValueError):
            recover(self.pilot, self.receipt, self.identity)

    def test_duplicate(self):
        self.receipt["trials"].append(self.receipt["trials"][0])
        with self.assertRaises(ValueError):
            recover(self.pilot, self.receipt, self.identity)


if __name__ == "__main__":
    unittest.main()
