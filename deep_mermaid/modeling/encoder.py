"""Frozen Qwen3-Embedding encoder: per-token hidden states as decoder memory."""

from __future__ import annotations

from typing import Optional

import torch
from torch import nn


class FrozenQwenEncoder(nn.Module):
    """Wraps an HF base model, freezes it and keeps it in eval mode.

    Note: Qwen3 attention is causal, so each position's state only covers the
    tokens before it; only the final token has seen the whole prompt.
    """

    def __init__(self, model: nn.Module):
        super().__init__()
        self.model = model
        self.model.requires_grad_(False)
        self.model.eval()

    @classmethod
    def from_pretrained(cls, name: str, dtype: Optional[torch.dtype] = None) -> "FrozenQwenEncoder":
        from transformers import AutoModel

        if dtype is None:
            dtype = torch.bfloat16 if torch.cuda.is_available() else torch.float32
        return cls(AutoModel.from_pretrained(name, dtype=dtype))

    @property
    def hidden_size(self) -> int:
        return self.model.config.hidden_size

    def train(self, mode: bool = True) -> "FrozenQwenEncoder":
        # Stay in eval mode (no dropout) even when the parent calls .train().
        super().train(False)
        return self

    @torch.no_grad()
    def forward(self, src_ids: torch.Tensor, src_mask: torch.Tensor) -> torch.Tensor:
        out = self.model(input_ids=src_ids, attention_mask=src_mask)
        return out.last_hidden_state.float()
