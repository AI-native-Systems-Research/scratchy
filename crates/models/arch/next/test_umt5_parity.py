# `umt5.py`, run by the oracle, against transformers' `UMT5EncoderModel`.
#
# A tiny encoder (every weight perturbed, so no default init hides a path) runs in float32; the
# oracle runs the DSL files in float64 over the same weights. The tiny config is shaped to reach
# every path: `num_heads * d_kv` is not `d_model`, and 20 rows over 8 buckets with a maximum
# distance of 16 reach the exact, the log-spaced and the clamped buckets of both directions. The
# gate is a relative max error of 1e-4, with and without padding, against both of transformers'
# attention implementations.
#
#   python -m unittest discover -s crates/models/arch/next -v
#
# Needs torch and transformers (CI pins both in the `world-models-oracle` job).
import sys
import unittest
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import oracle  # noqa: E402

from transformers import UMT5Config, UMT5EncoderModel  # noqa: E402
from transformers.models.umt5.modeling_umt5 import UMT5Attention  # noqa: E402

TOLERANCE = 1e-4

TINY = dict(
    vocab_size=64,
    d_model=32,
    num_heads=4,
    d_kv=12,
    d_ff=48,
    num_layers=2,
    relative_attention_num_buckets=8,
    relative_attention_max_distance=16,
    dropout_rate=0.0,
)
WORKLOAD = dict(text_len=20)
# umT5-XXL's (Wan2.1's text encoder's) bucket facts, at Wan's prompt length.
PUBLISHED = dict(relative_attention_num_buckets=32, relative_attention_max_distance=128, text_len=512)


def rel_err(got, want):
    return ((got - want.to(got.dtype)).abs().max() / want.abs().max()).item()


def reference_buckets(num_buckets, max_distance, length):
    config = UMT5Config(relative_attention_num_buckets=num_buckets, relative_attention_max_distance=max_distance)
    rel = torch.arange(length)[None, :] - torch.arange(length)[:, None]
    return UMT5Attention(config, has_relative_attention_bias=True)._relative_position_bucket(rel).flatten()


class Umt5Parity(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.manual_seed(0)
        config = UMT5Config(**TINY)
        cls.models = {}
        for impl in ("eager", "sdpa"):
            cls.models[impl] = UMT5EncoderModel._from_config(config, attn_implementation=impl).eval()
        model = cls.models["eager"]
        with torch.no_grad():
            for p in model.parameters():
                p.add_(0.1 * torch.randn_like(p))
        cls.models["sdpa"].load_state_dict(model.state_dict())
        bound = oracle.bounds("umt5", {"text_encoder": model.config.to_dict()}, WORKLOAD)
        cls.dsl = oracle.load("umt5", bound, model.state_dict())
        n = WORKLOAD["text_len"]
        cls.ids = torch.randint(0, TINY["vocab_size"], (n,))
        cls.right = torch.ones(n, dtype=torch.long)
        cls.right[n - 6 :] = 0  # the tokenizer's padding
        cls.left = torch.ones(n, dtype=torch.long)
        cls.left[:5] = 0

    def reference(self, impl, valid=None):
        with torch.no_grad():
            mask = None if valid is None else valid[None]
            return self.models[impl](input_ids=self.ids[None], attention_mask=mask).last_hidden_state[0]

    def test_buckets_are_transformers(self):
        n = WORKLOAD["text_len"]
        got = torch.tensor(self.dsl.BUCKETS)
        self.assertTrue(torch.equal(got, reference_buckets(TINY["relative_attention_num_buckets"], TINY["relative_attention_max_distance"], n)))
        # Every bucket is read but the one a key 0 rows after its query would (it is the query).
        half = TINY["relative_attention_num_buckets"] // 2
        self.assertEqual(set(self.dsl.BUCKETS), set(range(2 * half)) - {half})

    def test_published_buckets_are_transformers(self):
        p = PUBLISHED
        got = torch.tensor(self.dsl.relative_buckets(p["text_len"], p["relative_attention_num_buckets"], p["relative_attention_max_distance"]))
        self.assertTrue(torch.equal(got, reference_buckets(p["relative_attention_num_buckets"], p["relative_attention_max_distance"], p["text_len"])))

    def test_encoder_matches_without_padding(self):
        got = self.dsl.umt5(self.ids, torch.ones_like(self.ids))
        for impl in self.models:
            with self.subTest(impl=impl):
                self.assertLess(rel_err(got, self.reference(impl)), TOLERANCE)

    def test_encoder_matches_with_padding(self):
        for side, valid in (("right", self.right), ("left", self.left)):
            got = self.dsl.umt5(self.ids, valid)
            for impl in self.models:
                with self.subTest(side=side, impl=impl):
                    self.assertLess(rel_err(got, self.reference(impl, valid)), TOLERANCE)

    def test_padding_moves_the_rows(self):
        """The padded comparison is not the unpadded one again: padding changes every row."""
        full = self.dsl.umt5(self.ids, torch.ones_like(self.ids))
        padded = self.dsl.umt5(self.ids, self.right)
        moved = (padded - full).abs().amax(-1) / full.abs().max()
        self.assertTrue(bool((moved > 100 * TOLERANCE).all()), moved)

    def test_a_declared_shape_is_checked(self):
        with self.assertRaises(ValueError):
            self.dsl.umt5(self.ids[:-1], self.right[:-1])


if __name__ == "__main__":
    unittest.main()
