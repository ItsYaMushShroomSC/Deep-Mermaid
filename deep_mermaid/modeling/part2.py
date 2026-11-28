"""Part 2, the renderer: serialized graph -> Mermaid code (docs/plans/structured/006-renderer.md).

    graph tokens -> shared embedding + position + slot id -> graph encoder (3 layers)
                 -> decoder (the baseline's architecture, from scratch) -> code

No Qwen model is loaded: the renderer never sees the description (strict
bottleneck), so it needs only the tokenizer. One embedding table (Qwen vocab +
structural tokens) feeds the graph encoder and the decoder, and is the tied
output layer, restricted to the Qwen part since code has no structural tokens.
"""

from __future__ import annotations

from typing import Optional

import torch
import torch.nn.functional as F
from torch import nn

from deep_mermaid.config import ModelConfig, Part2Config
from deep_mermaid.contracts import IGNORE_INDEX
from deep_mermaid.data.dataset import SpecialTokens, special_tokens
from deep_mermaid.graph.head_vocab import HeadVocab
from deep_mermaid.graph.serialize import GraphTokens
from deep_mermaid.modeling.decoder import MermaidDecoder
from deep_mermaid.modeling.generation import decode
from deep_mermaid.modeling.seq2seq import Seq2SeqOutput


class GraphEncoder(nn.Module):
    """Pre-norm Transformer encoder over graph tokens; token embeddings come from the shared table."""

    def __init__(self, p2: Part2Config, mc: ModelConfig):
        super().__init__()
        self.max_len = p2.max_graph_len
        self.pos_emb = nn.Embedding(p2.max_graph_len, mc.d_model)
        self.slot_emb = nn.Embedding(p2.max_slots + 1, mc.d_model)  # 0 = graph level
        self.dropout = nn.Dropout(mc.dropout)
        layer = nn.TransformerEncoderLayer(d_model=mc.d_model, nhead=mc.n_heads, dim_feedforward=mc.d_ff,
                                           dropout=mc.dropout, activation="gelu", batch_first=True, norm_first=True)
        self.layers = nn.TransformerEncoder(layer, num_layers=p2.enc_layers, norm=nn.LayerNorm(mc.d_model),
                                            enable_nested_tensor=False)
        nn.init.normal_(self.pos_emb.weight, std=0.02)
        nn.init.normal_(self.slot_emb.weight, std=0.02)

    def forward(self, tok: torch.Tensor, slots: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """tok (B, S, D) token embeddings, slots (B, S), mask (B, S) 1=real -> (B, S, D)."""
        S = tok.shape[1]
        if S > self.max_len:
            raise ValueError(f"graph length {S} exceeds part2.max_graph_len={self.max_len}")
        x = self.dropout(tok + self.pos_emb(torch.arange(S, device=tok.device)) + self.slot_emb(slots))
        return self.layers(x, src_key_padding_mask=(mask == 0))


class Part2Renderer(nn.Module):
    def __init__(self, p2: Part2Config, mc: ModelConfig, hv: HeadVocab, base_vocab: int, specials: SpecialTokens):
        super().__init__()
        self.hv, self.specials, self.base_vocab = hv, specials, base_vocab
        self.gt = GraphTokens(hv, base_vocab, p2.max_slots)
        self.decoder = MermaidDecoder(base_vocab + len(self.gt), mc)  # its token_emb is the shared table
        self.graph_encoder = GraphEncoder(p2, mc)

    def encode(self, src_ids: torch.Tensor, src_slots: torch.Tensor, src_mask: torch.Tensor) -> torch.Tensor:
        return self.graph_encoder(self.decoder.token_emb(src_ids), src_slots, src_mask)

    def code_logits(self, hidden: torch.Tensor) -> torch.Tensor:
        """Tied output layer over the Qwen vocab only."""
        return F.linear(hidden, self.decoder.token_emb.weight[: self.base_vocab])

    def forward(self, batch, return_logits: bool = False) -> Seq2SeqOutput:
        memory = self.encode(batch.src_ids, batch.src_slots, batch.src_mask)
        hidden = self.decoder(batch.tgt_in, memory, batch.src_mask)
        real = batch.labels != IGNORE_INDEX
        loss = F.cross_entropy(self.code_logits(hidden[real]).float(), batch.labels[real])
        return Seq2SeqOutput(loss=loss, logits=self.code_logits(hidden) if return_logits else None)

    @torch.no_grad()
    def generate(self, src_ids: torch.Tensor, src_slots: torch.Tensor, src_mask: torch.Tensor, *,
                 temperature: float = 0.0, top_p: Optional[float] = None, max_new_tokens: int = 512,
                 generator: Optional[torch.Generator] = None, use_cache: bool = True) -> list[list[int]]:
        """Code token ids per example, without BOS/EOS. Greedy by default (decision 3)."""
        was = self.training
        self.eval()
        try:
            return decode(self.decoder, self.encode(src_ids, src_slots, src_mask), src_mask, self.specials,
                          temperature=temperature, top_p=top_p, max_new_tokens=max_new_tokens,
                          generator=generator, use_cache=use_cache, logits_fn=self.code_logits)
        finally:
            self.train(was)

    # checkpoints: no frozen part, so every weight is trainable
    def trainable_state_dict(self) -> dict[str, torch.Tensor]:
        return self.state_dict()

    def load_trainable_state_dict(self, sd: dict[str, torch.Tensor]) -> None:
        self.load_state_dict(sd, strict=True)

    def num_parameters(self, trainable_only: bool = False) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad or not trainable_only)


def build_part2(cfg, tokenizer, hv: Optional[HeadVocab] = None) -> Part2Renderer:
    hv = hv or HeadVocab.load(cfg.part2.vocab_path)
    return Part2Renderer(cfg.part2, cfg.model, hv, len(tokenizer), special_tokens(tokenizer))
