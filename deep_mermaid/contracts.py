"""Data contract shared by the data pipeline, model, training and eval.

- ``Example``: one normalized (text, code) pair after preprocessing (PR 2).
- ``Batch``: one padded training/eval batch produced by collate (PR 2) and
  consumed by the model (PR 3) and training loop (PR 5).

Alignment rule: ``tgt_in[:, t]`` is the decoder input used to predict
``labels[:, t]`` (i.e. labels are tgt_in shifted left by one, ending in EOS).
"""

from __future__ import annotations

from dataclasses import dataclass, fields
from typing import Optional, TypedDict

import torch

IGNORE_INDEX = -100


class _ExampleRequired(TypedDict):
    id: str  # stable sha1(source, text, code)[:12]; see deep_mermaid.data.preprocess.example_id
    text: str
    code: str
    diagram_type: str  # canonical type, e.g. "flowchart", "sequenceDiagram", "other:usecase"
    source: str  # HF dataset name


class Example(_ExampleRequired, total=False):
    # Structure-aware model only, set when the dataset spec names the columns (v7+):
    graph: str  # gold graph JSON, canonical entity order (Graph.from_json)
    code_renamed: str  # target code with IDs renamed to n0, n1, ... (architecture §6)


@dataclass
class Batch:
    src_ids: torch.LongTensor  # (B, S) right-padded with tokenizer pad id
    src_mask: torch.LongTensor  # (B, S) 1 = real token, 0 = pad
    tgt_in: torch.LongTensor  # (B, T) [BOS] + code tokens, padded with pad id
    labels: torch.LongTensor  # (B, T) code tokens + [EOS], padded with IGNORE_INDEX
    diagram_type: list[str]  # (B,)
    memory: Optional[torch.Tensor] = None  # (B, S, H) cached frozen-encoder states (PR 5); None -> run the encoder

    def to(self, device: torch.device | str, non_blocking: bool = False) -> "Batch":
        moved = {}
        for f in fields(self):
            v = getattr(self, f.name)
            moved[f.name] = v.to(device, non_blocking=non_blocking) if torch.is_tensor(v) else v
        return Batch(**moved)

    def __len__(self) -> int:
        return self.src_ids.shape[0]

    def validate(self) -> None:
        """Raise ValueError if shapes/dtypes/masks break the contract."""
        tensors = {"src_ids": self.src_ids, "src_mask": self.src_mask,
                   "tgt_in": self.tgt_in, "labels": self.labels}
        for name, t in tensors.items():
            if not torch.is_tensor(t) or t.dim() != 2:
                raise ValueError(f"{name} must be a 2-D tensor")
            if t.dtype != torch.long:
                raise ValueError(f"{name} must be torch.long, got {t.dtype}")
        B = self.src_ids.shape[0]
        if self.src_mask.shape != self.src_ids.shape:
            raise ValueError(f"src_mask {tuple(self.src_mask.shape)} != src_ids {tuple(self.src_ids.shape)}")
        if self.labels.shape != self.tgt_in.shape:
            raise ValueError(f"labels {tuple(self.labels.shape)} != tgt_in {tuple(self.tgt_in.shape)}")
        if self.tgt_in.shape[0] != B:
            raise ValueError("source and target batch sizes differ")
        if len(self.diagram_type) != B:
            raise ValueError(f"diagram_type has {len(self.diagram_type)} items, expected {B}")
        if not torch.all((self.src_mask == 0) | (self.src_mask == 1)):
            raise ValueError("src_mask must contain only 0/1")
        if not torch.all(self.src_mask.sum(dim=1) > 0):
            raise ValueError("every example needs at least one source token")
        if not torch.all((self.labels != IGNORE_INDEX).sum(dim=1) > 0):
            raise ValueError("every example needs at least one target label")
        if self.memory is not None and (self.memory.dim() != 3 or self.memory.shape[:2] != self.src_ids.shape):
            raise ValueError(f"memory {tuple(self.memory.shape)} must be (B, S, H) matching src_ids {tuple(self.src_ids.shape)}")
