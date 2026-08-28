from __future__ import annotations

import unittest

import torch

from tiny_lm.config import ModelConfig
from tiny_lm.model import CausalSelfAttention, RMSNorm, RotaryEmbedding, TransformerLM


def small_config(**overrides) -> ModelConfig:
    values = {
        "vocab_size": 257,
        "max_seq_len": 16,
        "d_model": 32,
        "n_layers": 2,
        "n_heads": 4,
        "n_kv_heads": 4,
        "mlp_ratio": 4.0,
        "dropout": 0.0,
        "norm_type": "rmsnorm",
        "positional_encoding": "rope",
        "activation": "swiglu",
    }
    values.update(overrides)
    return ModelConfig(**values)


class RMSNormTests(unittest.TestCase):
    def test_output_has_unit_rms(self) -> None:
        norm = RMSNorm(8, eps=1e-8)
        inputs = torch.randn(3, 4, 8)
        outputs = norm(inputs)
        rms = outputs.pow(2).mean(dim=-1).sqrt()
        self.assertEqual(outputs.shape, inputs.shape)
        self.assertTrue(torch.allclose(rms, torch.ones_like(rms), atol=1e-5))


class RotaryEmbeddingTests(unittest.TestCase):
    def test_rope_preserves_shape_and_changes_later_positions(self) -> None:
        rope = RotaryEmbedding(head_dim=8, max_seq_len=6)
        queries = torch.ones(2, 4, 6, 8)
        keys = torch.ones(2, 2, 6, 8)
        rotated_queries, rotated_keys = rope(queries, keys)
        self.assertEqual(rotated_queries.shape, queries.shape)
        self.assertEqual(rotated_keys.shape, keys.shape)
        self.assertFalse(torch.allclose(rotated_queries[:, :, 0], rotated_queries[:, :, 1]))


class AttentionTests(unittest.TestCase):
    def test_mha_and_gqa_shapes(self) -> None:
        inputs = torch.randn(2, 8, 32)
        for kv_heads in (4, 2, 1):
            attention = CausalSelfAttention(small_config(n_kv_heads=kv_heads))
            outputs = attention(inputs)
            self.assertEqual(outputs.shape, inputs.shape)

    def test_causal_mask_blocks_future_tokens(self) -> None:
        torch.manual_seed(7)
        model = TransformerLM(small_config()).eval()
        first = torch.tensor([[1, 2, 3, 4, 5]])
        second = torch.tensor([[1, 2, 99, 100, 101]])
        logits_first, _ = model(first)
        logits_second, _ = model(second)
        self.assertTrue(
            torch.allclose(logits_first[:, :2], logits_second[:, :2], atol=1e-6)
        )


class TransformerLMTests(unittest.TestCase):
    def test_forward_backward_for_baseline_and_modern_model(self) -> None:
        variants = (
            small_config(
                norm_type="layernorm",
                positional_encoding="learned",
                activation="gelu",
                n_kv_heads=4,
            ),
            small_config(
                norm_type="rmsnorm",
                positional_encoding="rope",
                activation="swiglu",
                n_kv_heads=2,
            ),
        )
        for config in variants:
            model = TransformerLM(config)
            inputs = torch.randint(0, config.vocab_size, (2, 12))
            targets = torch.randint(0, config.vocab_size, (2, 12))
            logits, loss = model(inputs, targets)
            self.assertEqual(logits.shape, (2, 12, config.vocab_size))
            self.assertIsNotNone(loss)
            assert loss is not None
            loss.backward()
            self.assertTrue(any(parameter.grad is not None for parameter in model.parameters()))

    def test_generation_extends_sequence(self) -> None:
        model = TransformerLM(small_config()).eval()
        prompt = torch.tensor([[65, 66, 67]])
        output = model.generate(prompt, max_new_tokens=3, top_k=10)
        self.assertEqual(output.shape, (1, 6))


if __name__ == "__main__":
    unittest.main()
