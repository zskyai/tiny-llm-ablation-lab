"""Typed experiment configuration with validation and JSON serialization."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict


@dataclass
class ModelConfig:
    vocab_size: int = 257
    max_seq_len: int = 256
    d_model: int = 256
    n_layers: int = 6
    n_heads: int = 8
    n_kv_heads: int = 8
    mlp_ratio: float = 4.0
    dropout: float = 0.0
    norm_type: str = "rmsnorm"
    positional_encoding: str = "rope"
    activation: str = "swiglu"
    norm_eps: float = 1e-5
    rope_base: float = 10000.0
    tie_embeddings: bool = True

    def validate(self) -> None:
        if self.vocab_size <= 1:
            raise ValueError("vocab_size must be greater than one")
        if self.max_seq_len <= 0 or self.d_model <= 0 or self.n_layers <= 0:
            raise ValueError("sequence length, model width, and layer count must be positive")
        if self.n_heads <= 0 or self.n_kv_heads <= 0:
            raise ValueError("n_heads and n_kv_heads must be positive")
        if self.d_model % self.n_heads != 0:
            raise ValueError("d_model must be divisible by n_heads")
        if self.n_heads % self.n_kv_heads != 0:
            raise ValueError("n_heads must be divisible by n_kv_heads for GQA")
        if (self.d_model // self.n_heads) % 2 != 0:
            raise ValueError("attention head dimension must be even for RoPE")
        if self.norm_type not in {"rmsnorm", "layernorm"}:
            raise ValueError("norm_type must be rmsnorm or layernorm")
        if self.positional_encoding not in {"rope", "learned"}:
            raise ValueError("positional_encoding must be rope or learned")
        if self.activation not in {"swiglu", "gelu"}:
            raise ValueError("activation must be swiglu or gelu")
        if not 0.0 <= self.dropout < 1.0:
            raise ValueError("dropout must be in [0, 1)")
        if self.mlp_ratio <= 0 or self.norm_eps <= 0 or self.rope_base <= 0:
            raise ValueError("mlp_ratio, norm_eps, and rope_base must be positive")


@dataclass
class DataConfig:
    train_path: str = "data/tinystories/train.bin"
    val_path: str = "data/tinystories/validation.bin"
    block_size: int = 256

    def validate(self, model: ModelConfig) -> None:
        if self.block_size <= 0:
            raise ValueError("block_size must be positive")
        if self.block_size > model.max_seq_len:
            raise ValueError("block_size cannot exceed model.max_seq_len")


@dataclass
class TrainConfig:
    seed: int = 1337
    batch_size: int = 16
    gradient_accumulation_steps: int = 1
    max_steps: int = 2000
    learning_rate: float = 3e-4
    min_learning_rate: float = 3e-5
    weight_decay: float = 0.1
    warmup_steps: int = 100
    grad_clip: float = 1.0
    eval_interval: int = 100
    eval_batches: int = 20
    log_interval: int = 10
    num_workers: int = 0
    device: str = "auto"
    dtype: str = "float32"
    compile_model: bool = False
    output_dir: str = "outputs/default"

    def validate(self) -> None:
        positive = {
            "batch_size": self.batch_size,
            "gradient_accumulation_steps": self.gradient_accumulation_steps,
            "max_steps": self.max_steps,
            "eval_interval": self.eval_interval,
            "eval_batches": self.eval_batches,
            "log_interval": self.log_interval,
        }
        for name, value in positive.items():
            if value <= 0:
                raise ValueError(f"{name} must be positive")
        if self.warmup_steps < 0 or self.warmup_steps > self.max_steps:
            raise ValueError("warmup_steps must be between zero and max_steps")
        if self.dtype not in {"float32", "float16", "bfloat16"}:
            raise ValueError("dtype must be float32, float16, or bfloat16")


@dataclass
class ExperimentConfig:
    model: ModelConfig = field(default_factory=ModelConfig)
    data: DataConfig = field(default_factory=DataConfig)
    train: TrainConfig = field(default_factory=TrainConfig)

    def validate(self) -> None:
        self.model.validate()
        self.data.validate(self.model)
        self.train.validate()

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @property
    def tokens_per_step(self) -> int:
        return (
            self.train.batch_size
            * self.data.block_size
            * self.train.gradient_accumulation_steps
        )

    @property
    def training_token_budget(self) -> int:
        return self.tokens_per_step * self.train.max_steps


def load_config(path: str | Path) -> ExperimentConfig:
    config_path = Path(path)
    with config_path.open("r", encoding="utf-8") as handle:
        raw = json.load(handle)
    config = ExperimentConfig(
        model=ModelConfig(**raw.get("model", {})),
        data=DataConfig(**raw.get("data", {})),
        train=TrainConfig(**raw.get("train", {})),
    )
    config.validate()
    return config


def save_config(config: ExperimentConfig, path: str | Path) -> None:
    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as handle:
        json.dump(config.to_dict(), handle, ensure_ascii=True, indent=2)
        handle.write("\n")
