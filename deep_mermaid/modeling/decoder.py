"""Transformer decoder trained from scratch, cross-attending to encoder memory."""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

from deep_mermaid.config import ModelConfig


class MermaidDecoder(nn.Module):
    """Pre-norm ``nn.TransformerDecoder`` with learned positions.

    The output projection is tied to the token embedding by computing logits
    with ``F.linear(hidden, token_emb.weight)``: there is no separate head
    module, so the weight appears once in ``state_dict`` (safetensors-safe).
    """

    def __init__(self, vocab_size: int, cfg: ModelConfig):
        super().__init__()
        if not cfg.tie_embeddings:
            raise NotImplementedError("the baseline decoder always ties input/output embeddings")
        self.max_positions = cfg.max_tgt_positions
        self.token_emb = nn.Embedding(vocab_size, cfg.d_model)
        self.pos_emb = nn.Embedding(cfg.max_tgt_positions, cfg.d_model)
        self.dropout = nn.Dropout(cfg.dropout)
        layer = nn.TransformerDecoderLayer(
            d_model=cfg.d_model, nhead=cfg.n_heads, dim_feedforward=cfg.d_ff,
            dropout=cfg.dropout, activation="gelu", batch_first=True, norm_first=True,
        )
        self.layers = nn.TransformerDecoder(layer, num_layers=cfg.n_layers, norm=nn.LayerNorm(cfg.d_model))
        nn.init.normal_(self.token_emb.weight, std=0.02)
        nn.init.normal_(self.pos_emb.weight, std=0.02)

    def forward(self, tgt_in: torch.Tensor, memory: torch.Tensor, memory_mask: torch.Tensor) -> torch.Tensor:
        """(B, T) ids, (B, S, D) memory, (B, S) 1=real/0=pad -> hidden (B, T, D)."""
        T = tgt_in.shape[1]
        if T > self.max_positions:
            raise ValueError(f"target length {T} exceeds max_tgt_positions={self.max_positions}")
        pos = torch.arange(T, device=tgt_in.device)
        x = self.dropout(self.token_emb(tgt_in) + self.pos_emb(pos))
        causal = torch.triu(torch.ones(T, T, dtype=torch.bool, device=tgt_in.device), diagonal=1)
        return self.layers(
            x, memory,
            tgt_mask=causal, tgt_is_causal=True,
            memory_key_padding_mask=(memory_mask == 0),
        )

    def logits(self, hidden: torch.Tensor) -> torch.Tensor:
        """(..., D) -> (..., V), tied to the token embedding."""
        return F.linear(hidden, self.token_emb.weight)
