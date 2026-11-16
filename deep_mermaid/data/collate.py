"""Pad tokenized items into a Batch (see deep_mermaid/contracts.py)."""

from __future__ import annotations

import torch

from deep_mermaid.contracts import IGNORE_INDEX, Batch
from deep_mermaid.data.dataset import SpecialTokens


class Collator:
    def __init__(self, specials: SpecialTokens):
        self.s = specials

    def __call__(self, items: list[dict]) -> Batch:
        B = len(items)
        S = max(len(it["src_ids"]) for it in items)
        T = max(len(it["tgt_ids"]) for it in items) + 1  # BOS/EOS

        src_ids = torch.full((B, S), self.s.pad_id, dtype=torch.long)
        # Mask from lengths: Qwen's trailing source token has the pad id.
        src_mask = torch.zeros((B, S), dtype=torch.long)
        tgt_in = torch.full((B, T), self.s.pad_id, dtype=torch.long)
        labels = torch.full((B, T), IGNORE_INDEX, dtype=torch.long)

        for b, it in enumerate(items):
            src, tgt = it["src_ids"], it["tgt_ids"]
            src_ids[b, : len(src)] = torch.tensor(src, dtype=torch.long)
            src_mask[b, : len(src)] = 1
            tgt_in[b, : len(tgt) + 1] = torch.tensor([self.s.bos_id, *tgt], dtype=torch.long)
            labels[b, : len(tgt) + 1] = torch.tensor([*tgt, self.s.eos_id], dtype=torch.long)

        memory = None
        if "memory" in items[0]:  # cached encoder states (PR 5): pad (S_i, H) -> (B, S, H) with zeros
            H = items[0]["memory"].shape[-1]
            memory = torch.zeros((B, S, H), dtype=items[0]["memory"].dtype)
            for b, it in enumerate(items):
                memory[b, : it["memory"].shape[0]] = it["memory"]

        return Batch(src_ids=src_ids, src_mask=src_mask, tgt_in=tgt_in, labels=labels,
                     diagram_type=[it["diagram_type"] for it in items], memory=memory)
