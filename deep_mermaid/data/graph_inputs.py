"""Renderer data: serialized gold graph -> renamed code (docs/plans/structured/006-renderer.md, step 2).

``RenderDataset`` wraps a MermaidDataset, so the renderer keeps the rows the
baseline and Part 1 keep. It also drops rows whose graph is over
``max_graph_len`` tokens or whose renamed code is over ``max_tgt_len`` (renaming
can make code longer). ``base_pos`` maps a base index to its position here.

Ablations (plan 008): ``drop_relations`` serializes each graph without its relations (A3);
``use_description`` also keeps the description's token ids (``desc_ids``) and, when the
base dataset carries cached encoder states, those states (``desc_memory``) (A1, A3).
"""

from __future__ import annotations

import copy
import logging
from dataclasses import dataclass, fields
from typing import Optional

import torch
from torch.utils.data import Dataset

from deep_mermaid.contracts import IGNORE_INDEX
from deep_mermaid.data.dataset import SpecialTokens, encode_target
from deep_mermaid.graph.schema import Graph
from deep_mermaid.graph.serialize import GraphTokens

log = logging.getLogger(__name__)


class RenderDataError(ValueError):
    pass


class RenderDataset(Dataset):
    def __init__(self, base, gt: GraphTokens, tokenizer, max_graph_len: int, max_tgt_len: int,
                 drop_relations: bool = False, use_description: bool = False):
        self.specials, self.split = base.specials, base.split
        tokenize = qwen_tokenize(tokenizer)
        self.examples, self._items, self.base_pos = [], [], {}
        self.drops = {"overlong_graph": 0, "overlong_renamed": 0}
        for i, ex in enumerate(base.examples):
            if not ex.get("graph") or not ex.get("code_renamed"):
                raise RenderDataError(f"example {ex['id']} needs graph and code_renamed; set the dataset's "
                                      "graph_field and renamed_code_field")
            g = Graph.from_json(ex["graph"])
            src, slots = gt.serialize(g.without_relations() if drop_relations else g, tokenize)
            tgt = encode_target(tokenizer, ex["code_renamed"])
            if len(src) > max_graph_len:
                self.drops["overlong_graph"] += 1
                continue
            if len(tgt) + 1 > max_tgt_len:
                self.drops["overlong_renamed"] += 1
                continue
            self.base_pos[i] = len(self._items)
            self.examples.append(ex)
            item = {"src_ids": src, "src_slots": slots, "tgt_ids": tgt, "diagram_type": ex["diagram_type"]}
            if use_description:
                b = base[i]
                item["desc_ids"] = b["src_ids"]
                if "memory" in b:
                    item["desc_memory"] = b["memory"]
            self._items.append(item)
        if any(self.drops.values()):
            log.log(logging.WARNING if self.split in ("val", "test") else logging.INFO,
                    "%s: renderer dropped %s of %d rows", self.split, self.drops, len(base.examples))

    def __len__(self) -> int:
        return len(self._items)

    def __getitem__(self, i: int) -> dict:
        return self._items[i]

    def subset(self, indices: list[int]) -> "RenderDataset":
        sub = copy.copy(self)
        sub.examples = [self.examples[i] for i in indices]
        sub._items = [self._items[i] for i in indices]
        sub.base_pos = {j: j for j in range(len(indices))}
        return sub


def qwen_tokenize(tokenizer):
    return lambda s: tokenizer(s, add_special_tokens=False)["input_ids"]


@dataclass
class RenderBatch:
    src_ids: torch.Tensor  # (B, S) graph tokens, padded with pad id
    src_slots: torch.Tensor  # (B, S) slot ids (0 = graph level / pad)
    src_mask: torch.Tensor  # (B, S) 1 = real, 0 = pad
    tgt_in: torch.Tensor  # (B, T) [BOS] + code
    labels: torch.Tensor  # (B, T) code + [EOS], padded with IGNORE_INDEX
    diagram_type: list[str]
    # description (ablations A1/A3 only): Qwen ids, mask, and cached encoder states when there are any
    desc_ids: Optional[torch.Tensor] = None  # (B, L)
    desc_mask: Optional[torch.Tensor] = None  # (B, L)
    desc_memory: Optional[torch.Tensor] = None  # (B, L, H)

    def to(self, device, non_blocking: bool = False) -> "RenderBatch":
        return RenderBatch(**{f.name: (v.to(device, non_blocking=non_blocking) if torch.is_tensor(v) else v)
                              for f in fields(self) for v in [getattr(self, f.name)]})

    def __len__(self) -> int:
        return self.src_ids.shape[0]


class RenderCollator:
    def __init__(self, specials: SpecialTokens):
        self.s = specials

    def sources(self, items: list[dict]) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        B, S = len(items), max(max(len(it["src_ids"]) for it in items), 1)
        src_ids = torch.full((B, S), self.s.pad_id, dtype=torch.long)
        src_slots = torch.zeros((B, S), dtype=torch.long)
        src_mask = torch.zeros((B, S), dtype=torch.long)
        for b, it in enumerate(items):
            n = len(it["src_ids"])
            src_ids[b, :n] = torch.tensor(it["src_ids"], dtype=torch.long)
            src_slots[b, :n] = torch.tensor(it["src_slots"], dtype=torch.long)
            src_mask[b, :n] = 1
        return src_ids, src_slots, src_mask

    def descriptions(self, items: list[dict]) -> tuple[Optional[torch.Tensor], ...]:
        """(desc_ids, desc_mask, desc_memory) for items with ``desc_ids``, else three Nones."""
        if "desc_ids" not in items[0]:
            return None, None, None
        from deep_mermaid.data.collate import pad_sources

        return pad_sources([{"src_ids": it["desc_ids"], **({"memory": it["desc_memory"]} if "desc_memory" in it
                                                              else {})} for it in items], self.s.pad_id)

    def __call__(self, items: list[dict]) -> RenderBatch:
        B = len(items)
        T = max(len(it["tgt_ids"]) for it in items) + 1
        tgt_in = torch.full((B, T), self.s.pad_id, dtype=torch.long)
        labels = torch.full((B, T), IGNORE_INDEX, dtype=torch.long)
        for b, it in enumerate(items):
            tgt = it["tgt_ids"]
            tgt_in[b, : len(tgt) + 1] = torch.tensor([self.s.bos_id, *tgt], dtype=torch.long)
            labels[b, : len(tgt) + 1] = torch.tensor([*tgt, self.s.eos_id], dtype=torch.long)
        src_ids, src_slots, src_mask = self.sources(items)
        return RenderBatch(src_ids, src_slots, src_mask, tgt_in, labels, [it["diagram_type"] for it in items],
                           *self.descriptions(items))
