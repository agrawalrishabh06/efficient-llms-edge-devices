"""Compact causal Transformer language model and seeded synthetic sequences.

``TinyTransformerLM`` is a pure PyTorch reference network. It downloads nothing
and is small enough to train and benchmark on CPU. It is not the (unspecified)
model that produced the IEEE ICMLAS 2025 abstract measurements.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass

import numpy as np
import torch
from torch import nn

__all__ = [
    "TinyTransformerLM",
    "TransformerConfig",
    "make_synthetic_sequences",
    "set_seed",
]


def set_seed(seed: int) -> None:
    """Seed Python, NumPy, and PyTorch RNGs for a reproducible CPU run."""
    if seed < 0:
        raise ValueError("seed must be >= 0")
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


@dataclass
class TransformerConfig:
    """Shape of a ``TinyTransformerLM``.

    ``d_model`` must be divisible by ``n_heads``. Dropout in ``[0, 1)`` keeps
    a single forward pass deterministic when it is left at zero.
    """

    vocab_size: int = 128
    d_model: int = 64
    n_heads: int = 4
    n_layers: int = 2
    d_ff: int = 128
    max_seq_len: int = 64
    dropout: float = 0.0

    def __post_init__(self) -> None:
        self.dropout = float(self.dropout)
        if self.vocab_size < 2:
            raise ValueError("vocab_size must be >= 2")
        if min(self.d_model, self.n_layers, self.d_ff, self.max_seq_len) < 1:
            raise ValueError("d_model, n_layers, d_ff, and max_seq_len must be positive")
        if self.n_heads < 1 or self.d_model % self.n_heads != 0:
            raise ValueError("d_model must be divisible by n_heads")
        if not 0.0 <= self.dropout < 1.0:
            raise ValueError("dropout must be in [0, 1)")


class CausalSelfAttention(nn.Module):
    """Multi-head self-attention with a boolean causal mask."""

    def __init__(self, config: TransformerConfig) -> None:
        super().__init__()
        self.n_heads = config.n_heads
        self.head_dim = config.d_model // config.n_heads
        self.qkv = nn.Linear(config.d_model, 3 * config.d_model, bias=True)
        self.proj = nn.Linear(config.d_model, config.d_model, bias=True)
        self.dropout = nn.Dropout(config.dropout)
        mask = torch.tril(torch.ones(config.max_seq_len, config.max_seq_len, dtype=torch.bool))
        self.register_buffer("causal_mask", mask.view(1, 1, config.max_seq_len, config.max_seq_len))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch, steps, channels = x.shape
        qkv = self.qkv(x)
        query, key, value = qkv.split(channels, dim=-1)
        query = query.view(batch, steps, self.n_heads, self.head_dim).transpose(1, 2)
        key = key.view(batch, steps, self.n_heads, self.head_dim).transpose(1, 2)
        value = value.view(batch, steps, self.n_heads, self.head_dim).transpose(1, 2)
        scores = (query @ key.transpose(-2, -1)) / math.sqrt(self.head_dim)
        causal = self.causal_mask[:, :, :steps, :steps]
        scores = scores.masked_fill(~causal, float("-inf"))
        weights = self.dropout(torch.softmax(scores, dim=-1))
        mixed = weights @ value
        mixed = mixed.transpose(1, 2).contiguous().view(batch, steps, channels)
        return self.dropout(self.proj(mixed))


class TransformerBlock(nn.Module):
    """Pre-norm residual attention block with a two-layer feed-forward network."""

    def __init__(self, config: TransformerConfig) -> None:
        super().__init__()
        self.ln1 = nn.LayerNorm(config.d_model)
        self.attn = CausalSelfAttention(config)
        self.ln2 = nn.LayerNorm(config.d_model)
        self.mlp = nn.Sequential(
            nn.Linear(config.d_model, config.d_ff, bias=True),
            nn.GELU(),
            nn.Linear(config.d_ff, config.d_model, bias=True),
            nn.Dropout(config.dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.ln1(x))
        x = x + self.mlp(self.ln2(x))
        return x


class TinyTransformerLM(nn.Module):
    """Causal Transformer language model used as the local CPU reference."""

    def __init__(self, config: TransformerConfig) -> None:
        super().__init__()
        self.config = config
        self.tok_emb = nn.Embedding(config.vocab_size, config.d_model)
        self.pos_emb = nn.Embedding(config.max_seq_len, config.d_model)
        self.drop = nn.Dropout(config.dropout)
        self.blocks = nn.ModuleList(TransformerBlock(config) for _ in range(config.n_layers))
        self.ln_f = nn.LayerNorm(config.d_model)
        self.lm_head = nn.Linear(config.d_model, config.vocab_size, bias=False)
        self.apply(self._init_weights)

    @staticmethod
    def _init_weights(module: nn.Module) -> None:
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward(
        self,
        input_ids: torch.Tensor,
        targets: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Return next-token logits and, when ``targets`` is set, the mean NLL.

        ``input_ids`` and ``targets`` have shape ``(batch, seq)``. Logits at
        position ``t`` depend only on tokens at positions ``<= t``.
        """
        if input_ids.ndim != 2:
            raise ValueError("input_ids must have shape (batch, seq)")
        if input_ids.dtype != torch.long:
            raise ValueError("input_ids must be torch.long token ids")
        batch, steps = input_ids.shape
        if batch < 1 or steps < 1:
            raise ValueError("input_ids must contain at least one token")
        if steps > self.config.max_seq_len:
            raise ValueError(
                f"sequence length {steps} exceeds max_seq_len {self.config.max_seq_len}"
            )
        if targets is not None:
            if targets.shape != input_ids.shape:
                raise ValueError("targets must match input_ids shape")
            if targets.dtype != torch.long:
                raise ValueError("targets must be torch.long")

        positions = torch.arange(steps, device=input_ids.device)
        hidden = self.drop(self.tok_emb(input_ids) + self.pos_emb(positions))
        for block in self.blocks:
            hidden = block(hidden)
        logits = self.lm_head(self.ln_f(hidden))
        loss = None
        if targets is not None:
            loss = torch.nn.functional.cross_entropy(
                logits.reshape(-1, logits.size(-1)),
                targets.reshape(-1),
            )
        return logits, loss


def make_synthetic_sequences(
    n_samples: int,
    seq_len: int,
    vocab_size: int,
    seed: int = 0,
    pattern: str = "arithmetic",
) -> tuple[torch.Tensor, torch.Tensor]:
    """Build a deterministic ``(inputs, targets)`` pair of shape ``(n_samples, seq_len)``.

    ``pattern='arithmetic'`` sets each next token to ``(token + 1) % vocab_size``,
    so a tiny model can learn the rule. ``pattern='random'`` draws i.i.d. tokens
    from a NumPy Generator seeded by ``seed``. Targets are the next-token labels
    aligned with ``inputs``.
    """
    if n_samples < 1 or seq_len < 1:
        raise ValueError("n_samples and seq_len must be positive")
    if vocab_size < 2:
        raise ValueError("vocab_size must be >= 2")
    if seed < 0:
        raise ValueError("seed must be >= 0")
    if pattern not in {"arithmetic", "random"}:
        raise ValueError("pattern must be 'arithmetic' or 'random'")

    rng = np.random.default_rng(seed)
    if pattern == "random":
        data = rng.integers(0, vocab_size, size=(n_samples, seq_len + 1), dtype=np.int64)
    else:
        start = rng.integers(0, vocab_size, size=(n_samples, 1), dtype=np.int64)
        steps = np.arange(seq_len + 1, dtype=np.int64).reshape(1, -1)
        data = (start + steps) % np.int64(vocab_size)
    tokens = torch.tensor(np.ascontiguousarray(data), dtype=torch.long)
    return tokens[:, :-1], tokens[:, 1:]
