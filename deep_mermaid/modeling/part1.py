"""Part 1: the structural predictor (docs/plans/structured/005-part1-predictor.md, architecture §5).

Cached description states H go through a bridge to d_model, with a type
token τ prepended. N learned entity queries plus one graph query (all with τ
added) run through a DETR-style decoder. After every layer the shared heads
read each slot: existence, kind, categorical attrs and a label embedding;
the graph slot gives the graph attrs. The pair head and the label decoder are
called by the loss (training) or the decoder (inference) on the slots they
need.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import torch
import torch.nn.functional as F
from torch import nn

from deep_mermaid.config import Part1Config
from deep_mermaid.graph.head_vocab import Head, HeadVocab
from deep_mermaid.modeling.label_decoder import LabelDecoder

MASKED = -1e9  # logit for values invalid for the diagram type


@dataclass
class SlotOutput:
    """Head outputs after one decoder layer. Logits are float32 and already type-masked."""

    q: torch.Tensor  # (B, N, D) entity slot vectors
    graph_vec: torch.Tensor  # (B, D) graph slot vector
    exist: torch.Tensor  # (B, N) logits
    kind: torch.Tensor  # (B, N, K)
    ent_attrs: dict[str, torch.Tensor]  # (B, N, V)
    label_emb: torch.Tensor  # (B, N, H) L2-normalized
    has_label: torch.Tensor  # (B, N) logits: does the entity have a label
    graph_attrs: dict[str, torch.Tensor]  # (B, V)


@dataclass
class Part1Output:
    layers: list[SlotOutput]  # one per decoder layer; the last is the prediction
    type_logits: torch.Tensor  # (B, n_types)
    type_ids: torch.Tensor  # (B,) the type the queries were conditioned on
    memory: torch.Tensor  # (B, 1+S, D) τ + bridged description, for the label decoder
    memory_mask: torch.Tensor  # (B, 1+S)
    loss: Optional[torch.Tensor] = None
    parts: dict[str, torch.Tensor] = field(default_factory=dict)  # final-layer loss parts (detached), for logging

    @property
    def final(self) -> SlotOutput:
        return self.layers[-1]


class StructuralPredictor(nn.Module):
    def __init__(self, cfg: Part1Config, hv: HeadVocab, vocab_size: int, hidden_size: int,
                 encoder: Optional[nn.Module] = None):
        super().__init__()
        self.cfg, self.hv = cfg, hv
        d = cfg.d_model
        self.encoder = encoder  # frozen; only needed when the batch carries no cached memory
        self.bridge = nn.Sequential(nn.Linear(hidden_size, d), nn.LayerNorm(d))
        self.type_emb = nn.Embedding(len(hv.types), d)
        self.queries = nn.Embedding(cfg.n_queries + 1, d)  # last = graph slot
        self.layers = nn.ModuleList([
            nn.TransformerDecoderLayer(d_model=d, nhead=cfg.n_heads, dim_feedforward=cfg.d_ff, dropout=cfg.dropout,
                                       activation="gelu", batch_first=True, norm_first=True)
            for _ in range(cfg.n_layers)
        ])
        self.norm = nn.LayerNorm(d)  # shared by every layer's outputs (DETR)
        self.type_head = nn.Linear(d, len(hv.types))
        self.exist_head = nn.Linear(d, 1)
        self.kind_head = nn.Linear(d, len(hv.entity_kind))
        self.ent_attr_heads = nn.ModuleDict({n: nn.Linear(d, len(h)) for n, h in hv.entity_attrs.items()})
        self.label_emb_head = nn.Linear(d, hidden_size)
        self.has_label_head = nn.Linear(d, 1)  # decoding writes a label only when this says so
        self.graph_attr_heads = nn.ModuleDict({n: nn.Linear(d, len(h)) for n, h in hv.graph_attrs.items()})
        # relation heads; none with predict_relations=false (ablation A3, plan 008)
        rel = cfg.predict_relations
        self.pair_mlp = (nn.Sequential(nn.Linear(3 * d, d), nn.GELU(), nn.Linear(d, d), nn.LayerNorm(d))
                         if rel else None)
        self.rel_kind_head = nn.Linear(d, len(hv.relation_kind)) if rel else None
        self.rel_has_label_head = nn.Linear(d, 1) if rel else None
        # only with rel_label_loss=nce, so checkpoints trained without it load unchanged
        self.rel_label_emb_head = nn.Linear(d, hidden_size) if rel and cfg.rel_label_loss == "nce" else None
        self.rel_attr_heads = nn.ModuleDict({n: nn.Linear(d, len(h)) for n, h in hv.relation_attrs.items()}
                                            if rel else {})
        self.label_decoder = LabelDecoder(vocab_size, len(hv.fields), d, cfg.label_layers, cfg.n_heads, cfg.d_ff,
                                          cfg.dropout, cfg.label_max_positions)
        nn.init.normal_(self.queries.weight, std=0.02)
        nn.init.normal_(self.type_emb.weight, std=0.02)

        # Per-type masks, (n_types, V) each. Not saved: rebuilt from the vocab.
        self._masks: dict[str, torch.Tensor] = {}
        self._add_mask("kind", hv.entity_kind)
        self._add_mask("rel_kind", hv.relation_kind)
        for group, heads in (("ent", hv.entity_attrs), ("rel", hv.relation_attrs), ("graph", hv.graph_attrs)):
            for n, h in heads.items():
                self._add_mask(f"{group}.{n}", h)

    def _add_mask(self, key: str, head: Head) -> None:
        name = "mask_" + key.replace(".", "__")
        self.register_buffer(name, self.hv.stacked_masks(head), persistent=False)
        self._masks[key] = name

    def mask(self, key: str, logits: torch.Tensor, type_ids: torch.Tensor) -> torch.Tensor:
        """Mask ``logits`` (B, ..., V) by the rows of ``type_ids`` (B,)."""
        m = getattr(self, self._masks[key])[type_ids]
        while m.dim() < logits.dim():
            m = m.unsqueeze(-2)
        return logits.float().masked_fill(~m, MASKED)

    # ------------------------------------------------------------------ forward

    def memory_from(self, batch) -> tuple[torch.Tensor, torch.Tensor]:
        if batch.memory is not None:
            h = batch.memory.float()
        elif self.encoder is not None:
            h = self.encoder(batch.src_ids, batch.src_mask)
        else:
            raise ValueError("batch has no cached memory and the model has no encoder")
        return self.bridge(h), batch.src_mask

    def forward(self, batch, type_ids: Optional[torch.Tensor] = None, criterion=None) -> Part1Output:
        """Run the slots. ``type_ids``: the type to condition on. None uses the gold type when a
        ``criterion`` is given (the loss needs the gold type's masks: a wrongly predicted type
        would mask out the gold classes), else the type head's prediction. With ``criterion``,
        also the loss."""
        if type_ids is None and criterion is not None:
            type_ids = batch.type_ids
        mem, mask = self.memory_from(batch)
        B = mem.shape[0]
        last = mask.sum(1) - 1  # Qwen attention is causal: only the last real token has read everything
        type_logits = self.type_head(mem[torch.arange(B, device=mem.device), last]).float()
        if type_ids is None:
            type_ids = type_logits.argmax(-1)
        tau = self.type_emb(type_ids)  # (B, D)
        memory = torch.cat([tau[:, None], mem], dim=1)
        memory_mask = torch.cat([torch.ones_like(mask[:, :1]), mask], dim=1)

        x = self.queries.weight[None].expand(B, -1, -1) + tau[:, None]
        outs = []
        for layer in self.layers:
            x = layer(x, memory, memory_key_padding_mask=(memory_mask == 0))
            outs.append(self._heads(self.norm(x), type_ids))
        out = Part1Output(layers=outs, type_logits=type_logits, type_ids=type_ids,
                          memory=memory, memory_mask=memory_mask)
        if criterion is not None:
            out.loss, out.parts = criterion(self, out, batch)
        return out

    def _heads(self, h: torch.Tensor, type_ids: torch.Tensor) -> SlotOutput:
        q, g = h[:, :-1], h[:, -1]
        return SlotOutput(
            q=q, graph_vec=g,
            exist=self.exist_head(q).squeeze(-1).float(),
            kind=self.mask("kind", self.kind_head(q), type_ids),
            ent_attrs={n: self.mask(f"ent.{n}", head(q), type_ids) for n, head in self.ent_attr_heads.items()},
            label_emb=F.normalize(self.label_emb_head(q).float(), dim=-1),
            has_label=self.has_label_head(q).squeeze(-1).float(),
            graph_attrs={n: self.mask(f"graph.{n}", head(g), type_ids) for n, head in self.graph_attr_heads.items()},
        )

    # ------------------------------------------------------- pair head (called on demand)

    def pair_vectors(self, qi: torch.Tensor, qj: torch.Tensor) -> torch.Tensor:
        """(P, D), (P, D) ordered (src, tgt) slot vectors -> (P, D) pair vectors."""
        return self.pair_mlp(torch.cat([qi, qj, qi * qj], dim=-1))

    def rel_kind_logits(self, pv: torch.Tensor, type_ids: torch.Tensor) -> torch.Tensor:
        return self.mask("rel_kind", self.rel_kind_head(pv), type_ids)

    def rel_has_label_logits(self, pv: torch.Tensor) -> torch.Tensor:
        return self.rel_has_label_head(pv).squeeze(-1).float()

    def rel_attr_logits(self, pv: torch.Tensor, type_ids: torch.Tensor) -> dict[str, torch.Tensor]:
        return {n: self.mask(f"rel.{n}", head(pv), type_ids) for n, head in self.rel_attr_heads.items()}

    # ------------------------------------------------------------- checkpoints

    def trainable_state_dict(self) -> dict[str, torch.Tensor]:
        """Everything but the frozen encoder, which is re-loaded by name."""
        return {k: v for k, v in self.state_dict().items() if not k.startswith("encoder.")}

    def load_trainable_state_dict(self, sd: dict[str, torch.Tensor]) -> None:
        bad = [k for k in sd if k.startswith("encoder.")]
        if bad:
            raise KeyError(f"checkpoint unexpectedly contains encoder weights: {bad[:3]}")
        result = self.load_state_dict(sd, strict=False)
        missing = [k for k in result.missing_keys if not k.startswith("encoder.")]
        if missing or result.unexpected_keys:
            raise KeyError(f"checkpoint mismatch: missing={missing}, unexpected={result.unexpected_keys}")

    def num_parameters(self, trainable_only: bool = False) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad or not trainable_only)


def build_part1(cfg, tokenizer, hv: Optional[HeadVocab] = None, load_encoder: bool = True) -> StructuralPredictor:
    """Part 1 for ``cfg`` (a Config). ``load_encoder=False`` skips the frozen encoder (cached memory only)."""
    from deep_mermaid.modeling.encoder import FrozenQwenEncoder

    hv = hv or HeadVocab.load(cfg.part1.vocab_path)
    encoder = FrozenQwenEncoder.from_pretrained(cfg.model.encoder_name) if load_encoder else None
    hidden = encoder.hidden_size if encoder is not None else _hidden_size(cfg.model.encoder_name)
    return StructuralPredictor(cfg.part1, hv, len(tokenizer), hidden, encoder)


def _hidden_size(name: str) -> int:
    from transformers import AutoConfig

    return AutoConfig.from_pretrained(name).hidden_size
