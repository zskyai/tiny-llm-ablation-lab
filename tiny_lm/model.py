"""A compact decoder-only Transformer with explicit modern architecture choices."""

from __future__ import annotations

import math
from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import ModelConfig


class RMSNorm(nn.Module):
    """Root mean square normalization with a learned per-channel scale."""

    def __init__(self, dimension: int, eps: float = 1e-5) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dimension))

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        input_dtype = inputs.dtype
        normalized = inputs.float()
        normalized = normalized * torch.rsqrt(
            normalized.pow(2).mean(dim=-1, keepdim=True) + self.eps
        )
        return normalized.to(input_dtype) * self.weight


def rotate_half(inputs: torch.Tensor) -> torch.Tensor:
    first, second = inputs.chunk(2, dim=-1)
    return torch.cat((-second, first), dim=-1)


class RotaryEmbedding(nn.Module):
    """Precomputed rotary position embedding cache."""

    def __init__(self, head_dim: int, max_seq_len: int, base: float = 10000.0) -> None:
        super().__init__()
        if head_dim % 2 != 0:
            raise ValueError("RoPE requires an even head dimension")
        inverse_frequency = 1.0 / (
            base ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim)
        )
        positions = torch.arange(max_seq_len, dtype=torch.float32)
        frequencies = torch.outer(positions, inverse_frequency)
        embeddings = torch.cat((frequencies, frequencies), dim=-1)
        self.register_buffer("cos_cache", embeddings.cos()[None, None, :, :], persistent=False)
        self.register_buffer("sin_cache", embeddings.sin()[None, None, :, :], persistent=False)

    def forward(
        self, queries: torch.Tensor, keys: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        sequence_length = queries.size(-2)
        cos = self.cos_cache[:, :, :sequence_length].to(dtype=queries.dtype)
        sin = self.sin_cache[:, :, :sequence_length].to(dtype=queries.dtype)
        rotated_queries = queries * cos + rotate_half(queries) * sin
        rotated_keys = keys * cos + rotate_half(keys) * sin
        return rotated_queries, rotated_keys


def build_norm(config: ModelConfig) -> nn.Module:
    if config.norm_type == "rmsnorm":
        return RMSNorm(config.d_model, config.norm_eps)
    return nn.LayerNorm(config.d_model, eps=config.norm_eps)


def _round_to_multiple(value: float, multiple: int = 8) -> int:
    return max(multiple, int(math.ceil(value / multiple) * multiple))


class SwiGLU(nn.Module):
    """Parameter-matched gated MLP used by many modern decoder LMs."""

    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        hidden_dim = _round_to_multiple(2.0 * config.mlp_ratio * config.d_model / 3.0)
        self.gate_projection = nn.Linear(config.d_model, hidden_dim, bias=False)
        self.up_projection = nn.Linear(config.d_model, hidden_dim, bias=False)
        self.down_projection = nn.Linear(hidden_dim, config.d_model, bias=False)
        self.dropout = nn.Dropout(config.dropout)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        hidden = F.silu(self.gate_projection(inputs)) * self.up_projection(inputs)
        return self.dropout(self.down_projection(hidden))


class GELUMLP(nn.Module):
    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        hidden_dim = _round_to_multiple(config.mlp_ratio * config.d_model)
        self.up_projection = nn.Linear(config.d_model, hidden_dim, bias=False)
        self.down_projection = nn.Linear(hidden_dim, config.d_model, bias=False)
        self.dropout = nn.Dropout(config.dropout)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        return self.dropout(self.down_projection(F.gelu(self.up_projection(inputs))))


class CausalSelfAttention(nn.Module):
    """Causal attention supporting both MHA and grouped-query attention."""

    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.n_heads = config.n_heads
        self.n_kv_heads = config.n_kv_heads
        self.head_dim = config.d_model // config.n_heads
        self.dropout_probability = config.dropout

        self.query_projection = nn.Linear(config.d_model, config.d_model, bias=False)
        kv_width = self.n_kv_heads * self.head_dim
        self.key_projection = nn.Linear(config.d_model, kv_width, bias=False)
        self.value_projection = nn.Linear(config.d_model, kv_width, bias=False)
        self.output_projection = nn.Linear(config.d_model, config.d_model, bias=False)
        self.output_dropout = nn.Dropout(config.dropout)
        self.rope: Optional[RotaryEmbedding] = None
        if config.positional_encoding == "rope":
            self.rope = RotaryEmbedding(
                self.head_dim, config.max_seq_len, base=config.rope_base
            )

    def _shape(self, tensor: torch.Tensor, n_heads: int) -> torch.Tensor:
        batch_size, sequence_length, _ = tensor.shape
        return tensor.view(batch_size, sequence_length, n_heads, self.head_dim).transpose(1, 2)

    def _repeat_kv(self, tensor: torch.Tensor) -> torch.Tensor:
        repeats = self.n_heads // self.n_kv_heads
        if repeats == 1:
            return tensor
        return tensor.repeat_interleave(repeats, dim=1)

    def _attention(
        self, queries: torch.Tensor, keys: torch.Tensor, values: torch.Tensor
    ) -> torch.Tensor:
        dropout = self.dropout_probability if self.training else 0.0
        if hasattr(F, "scaled_dot_product_attention"):
            return F.scaled_dot_product_attention(
                queries,
                keys,
                values,
                attn_mask=None,
                dropout_p=dropout,
                is_causal=True,
            )

        sequence_length = queries.size(-2)
        scores = queries @ keys.transpose(-2, -1) / math.sqrt(self.head_dim)
        causal_mask = torch.ones(
            sequence_length, sequence_length, device=scores.device, dtype=torch.bool
        ).tril()
        scores = scores.masked_fill(~causal_mask, torch.finfo(scores.dtype).min)
        probabilities = F.softmax(scores, dim=-1)
        probabilities = F.dropout(probabilities, p=dropout, training=self.training)
        return probabilities @ values

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        batch_size, sequence_length, model_width = inputs.shape
        queries = self._shape(self.query_projection(inputs), self.n_heads)
        keys = self._shape(self.key_projection(inputs), self.n_kv_heads)
        values = self._shape(self.value_projection(inputs), self.n_kv_heads)

        if self.rope is not None:
            queries, keys = self.rope(queries, keys)

        keys = self._repeat_kv(keys)
        values = self._repeat_kv(values)
        attended = self._attention(queries, keys, values)
        attended = attended.transpose(1, 2).contiguous().view(
            batch_size, sequence_length, model_width
        )
        return self.output_dropout(self.output_projection(attended))


class TransformerBlock(nn.Module):
    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.attention_norm = build_norm(config)
        self.attention = CausalSelfAttention(config)
        self.mlp_norm = build_norm(config)
        self.mlp = SwiGLU(config) if config.activation == "swiglu" else GELUMLP(config)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        hidden = inputs + self.attention(self.attention_norm(inputs))
        return hidden + self.mlp(self.mlp_norm(hidden))


class TransformerLM(nn.Module):
    """Decoder-only language model exposing loss and simple autoregressive generation."""

    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        config.validate()
        self.config = config
        self.token_embedding = nn.Embedding(config.vocab_size, config.d_model)
        self.position_embedding: Optional[nn.Embedding] = None
        if config.positional_encoding == "learned":
            self.position_embedding = nn.Embedding(config.max_seq_len, config.d_model)
        self.embedding_dropout = nn.Dropout(config.dropout)
        self.blocks = nn.ModuleList(
            TransformerBlock(config) for _ in range(config.n_layers)
        )
        self.final_norm = build_norm(config)
        self.output_projection = nn.Linear(config.d_model, config.vocab_size, bias=False)
        if config.tie_embeddings:
            self.output_projection.weight = self.token_embedding.weight
        self.apply(self._initialize_weights)

    def _initialize_weights(self, module: nn.Module) -> None:
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward(
        self, token_ids: torch.Tensor, targets: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        _, sequence_length = token_ids.shape
        if sequence_length > self.config.max_seq_len:
            raise ValueError(
                f"sequence length {sequence_length} exceeds max_seq_len "
                f"{self.config.max_seq_len}"
            )
        hidden = self.token_embedding(token_ids)
        if self.position_embedding is not None:
            positions = torch.arange(sequence_length, device=token_ids.device)
            hidden = hidden + self.position_embedding(positions)[None, :, :]
        hidden = self.embedding_dropout(hidden)
        for block in self.blocks:
            hidden = block(hidden)
        logits = self.output_projection(self.final_norm(hidden))
        loss: Optional[torch.Tensor] = None
        if targets is not None:
            loss = F.cross_entropy(
                logits.reshape(-1, logits.size(-1)), targets.reshape(-1)
            )
        return logits, loss

    @torch.no_grad()
    def generate(
        self,
        token_ids: torch.Tensor,
        max_new_tokens: int,
        temperature: float = 1.0,
        top_k: Optional[int] = None,
    ) -> torch.Tensor:
        if temperature <= 0:
            raise ValueError("temperature must be positive")
        for _ in range(max_new_tokens):
            context = token_ids[:, -self.config.max_seq_len :]
            logits, _ = self(context)
            next_logits = logits[:, -1, :] / temperature
            if top_k is not None:
                top_values, _ = torch.topk(next_logits, min(top_k, next_logits.size(-1)))
                next_logits[next_logits < top_values[:, [-1]]] = -float("inf")
            probabilities = F.softmax(next_logits, dim=-1)
            next_token = torch.multinomial(probabilities, num_samples=1)
            token_ids = torch.cat((token_ids, next_token), dim=1)
        return token_ids

    def parameter_count(self) -> int:
        return sum(parameter.numel() for parameter in self.parameters())
