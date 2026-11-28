"""Part 1's shared label decoder (docs/plans/structured/005-part1-predictor.md).

Writes every piece of text in the graph: entity labels, relation labels and
free-text attrs. Position 0 is a prefix built from the slot (or pair, or graph
slot) vector plus a learned field embedding saying what to write; later
positions are the label's tokens. It cross-attends to the description memory,
which is how it copies words. The output projection is tied to the token
embedding, as in the baseline decoder.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

from deep_mermaid.contracts import IGNORE_INDEX


class LabelDecoder(nn.Module):
    def __init__(self, vocab_size: int, n_fields: int, d_model: int, n_layers: int, n_heads: int,
                 d_ff: int, dropout: float, max_positions: int):
        super().__init__()
        self.max_positions = max_positions
        self.token_emb = nn.Embedding(vocab_size, d_model)
        self.pos_emb = nn.Embedding(max_positions, d_model)
        self.field_emb = nn.Embedding(n_fields, d_model)
        self.prefix_proj = nn.Linear(d_model, d_model)
        self.dropout = nn.Dropout(dropout)
        layer = nn.TransformerDecoderLayer(d_model=d_model, nhead=n_heads, dim_feedforward=d_ff, dropout=dropout,
                                           activation="gelu", batch_first=True, norm_first=True)
        self.layers = nn.TransformerDecoder(layer, num_layers=n_layers, norm=nn.LayerNorm(d_model))
        for emb in (self.token_emb, self.pos_emb, self.field_emb):
            nn.init.normal_(emb.weight, std=0.02)

    def forward(self, prefix: torch.Tensor, field: torch.Tensor, tokens_in: torch.Tensor,
                memory: torch.Tensor, memory_mask: torch.Tensor) -> torch.Tensor:
        """prefix (M, D), field (M,), tokens_in (M, L) with position 0 unused,
        memory (M, S, D), memory_mask (M, S) 1=real -> hidden (M, L, D)."""
        L = tokens_in.shape[1]
        if L > self.max_positions:
            raise ValueError(f"label length {L} exceeds label_max_positions={self.max_positions}")
        first = (self.prefix_proj(prefix) + self.field_emb(field))[:, None]
        x = torch.cat([first, self.token_emb(tokens_in[:, 1:])], dim=1)
        x = self.dropout(x + self.pos_emb(torch.arange(L, device=x.device)))
        causal = torch.triu(torch.ones(L, L, dtype=torch.bool, device=x.device), diagonal=1)
        return self.layers(x, memory, tgt_mask=causal, tgt_is_causal=True,
                           memory_key_padding_mask=(memory_mask == 0))

    def logits(self, hidden: torch.Tensor) -> torch.Tensor:
        return F.linear(hidden, self.token_emb.weight)

    def token_loss_sum(self, prefix, field, tokens_in, labels, memory, memory_mask) -> tuple[torch.Tensor, int]:
        """(summed token CE, number of target tokens); logits only at real positions."""
        if labels.shape[0] == 0:
            return prefix.sum() * 0.0, 0
        hidden = self(prefix, field, tokens_in, memory, memory_mask)
        real = labels != IGNORE_INDEX
        logits = self.logits(hidden[real]).float()
        return F.cross_entropy(logits, labels[real], reduction="sum"), int(real.sum())
