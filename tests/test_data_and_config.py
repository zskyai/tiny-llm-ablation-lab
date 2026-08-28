from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np

from tiny_lm.config import ExperimentConfig, ModelConfig
from tiny_lm.data import ByteTokenizer, TokenBlockDataset


class ByteTokenizerTests(unittest.TestCase):
    def test_utf8_round_trip(self) -> None:
        tokenizer = ByteTokenizer()
        text = "A small story."
        token_ids = tokenizer.encode(text)
        self.assertEqual(token_ids[-1], tokenizer.eos_token_id)
        self.assertEqual(tokenizer.decode(token_ids), text)


class TokenBlockDatasetTests(unittest.TestCase):
    def test_next_token_shift(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            path = Path(temporary_directory) / "tokens.bin"
            np.arange(21, dtype="<u2").tofile(path)
            dataset = TokenBlockDataset(path, block_size=5)
            inputs, targets = dataset[1]
            self.assertEqual(inputs.tolist(), [5, 6, 7, 8, 9])
            self.assertEqual(targets.tolist(), [6, 7, 8, 9, 10])
            self.assertEqual(len(dataset), 4)
            dataset.close()


class ConfigTests(unittest.TestCase):
    def test_training_token_budget(self) -> None:
        config = ExperimentConfig()
        config.data.block_size = 128
        config.model.max_seq_len = 128
        config.train.batch_size = 4
        config.train.gradient_accumulation_steps = 2
        config.train.max_steps = 10
        config.train.warmup_steps = 0
        config.validate()
        self.assertEqual(config.tokens_per_step, 1024)
        self.assertEqual(config.training_token_budget, 10240)

    def test_invalid_gqa_configuration_is_rejected(self) -> None:
        config = ModelConfig(d_model=48, n_heads=6, n_kv_heads=4)
        with self.assertRaises(ValueError):
            config.validate()

    def test_zero_attention_heads_are_rejected_cleanly(self) -> None:
        config = ModelConfig(n_heads=0, n_kv_heads=0)
        with self.assertRaisesRegex(ValueError, "must be positive"):
            config.validate()


if __name__ == "__main__":
    unittest.main()
