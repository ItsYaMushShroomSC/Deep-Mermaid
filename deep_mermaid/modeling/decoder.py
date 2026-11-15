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

    # ------------------------------------------------- incremental decoding
    # KV-cached generation (docs/plans/05a-kv-cache.md). These reuse the
    # weights of the nn.TransformerDecoder layers above and must stay
    # numerically equivalent to forward(); tests/test_kv_cache.py checks it.
    # Eval mode only: no dropout is applied here.

    def precompute_memory_kv(self, memory: torch.Tensor) -> list[tuple[torch.Tensor, torch.Tensor]]:
        """Cross-attention keys/values for every layer, computed once per generate() call.

        memory (B, S, D) -> per layer (k, v), each (B, heads, S, D/heads).
        """
        out = []
        for layer in self.layers.layers:
            mha = layer.multihead_attn
            out.append((_heads(_in_proj(mha, memory, 1), mha.num_heads),
                        _heads(_in_proj(mha, memory, 2), mha.num_heads)))
        return out

    def step(self, token_ids: torch.Tensor, pos: int, memory_kv: list, memory_mask: torch.Tensor,
             cache: list) -> torch.Tensor:
        """Run one new position through the decoder.

        token_ids (B,) at position ``pos``; memory_mask (B, S) 1=real/0=pad;
        cache is a per-layer [k, v] list (None before the first step), appended
        in place. Returns the final hidden state (B, D).
        """
        if pos >= self.max_positions:
            raise ValueError(f"position {pos} exceeds max_tgt_positions={self.max_positions}")
        B = token_ids.shape[0]
        x = (self.token_emb(token_ids) + self.pos_emb.weight[pos])[:, None]   # (B, 1, D)
        attend_src = (memory_mask != 0)[:, None, None, :]                      # (B, 1, 1, S) True = attend
        for layer, (mk, mv), kv in zip(self.layers.layers, memory_kv, cache):
            sa, ca = layer.self_attn, layer.multihead_attn
            # self-attention over all positions so far (the cache) plus this one
            y = layer.norm1(x)
            q, k, v = (_heads(_in_proj(sa, y, i), sa.num_heads) for i in range(3))
            kv[0] = k if kv[0] is None else torch.cat([kv[0], k], dim=2)
            kv[1] = v if kv[1] is None else torch.cat([kv[1], v], dim=2)
            a = F.scaled_dot_product_attention(q, kv[0], kv[1])
            x = x + sa.out_proj(a.transpose(1, 2).reshape(B, 1, -1))
            # cross-attention to the (precomputed) encoder memory
            q = _heads(_in_proj(ca, layer.norm2(x), 0), ca.num_heads)
            a = F.scaled_dot_product_attention(q, mk, mv, attn_mask=attend_src)
            x = x + ca.out_proj(a.transpose(1, 2).reshape(B, 1, -1))
            # feed-forward
            x = x + layer.linear2(layer.activation(layer.linear1(layer.norm3(x))))
        return self.layers.norm(x[:, 0])

    def empty_cache(self) -> list:
        return [[None, None] for _ in self.layers.layers]


def _in_proj(mha: nn.MultiheadAttention, x: torch.Tensor, which: int) -> torch.Tensor:
    """Project x with the q (0), k (1) or v (2) slice of a packed MultiheadAttention in_proj."""
    d = mha.embed_dim
    w = mha.in_proj_weight[which * d:(which + 1) * d]
    b = None if mha.in_proj_bias is None else mha.in_proj_bias[which * d:(which + 1) * d]
    return F.linear(x, w, b)


def _heads(x: torch.Tensor, n_heads: int) -> torch.Tensor:
    """(B, T, D) -> (B, heads, T, D/heads)."""
    B, T, D = x.shape
    return x.view(B, T, n_heads, D // n_heads).transpose(1, 2)
