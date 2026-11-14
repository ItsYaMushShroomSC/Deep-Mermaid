"""Dataset loading, preprocessing, tokenization and collation.

Main entry point: ``get_dataloaders(cfg)``.
"""

from __future__ import annotations

import torch
from torch.utils.data import DataLoader

from deep_mermaid.config import Config
from deep_mermaid.data.collate import Collator
from deep_mermaid.data.dataset import MermaidDataset, SpecialTokens, load_tokenizer, special_tokens
from deep_mermaid.data.diagram_types import infer_diagram_type
from deep_mermaid.data.registry import load_examples

__all__ = [
    "Collator", "MermaidDataset", "SpecialTokens", "build_datasets", "get_dataloaders",
    "infer_diagram_type", "load_examples", "load_tokenizer", "special_tokens",
]


def build_datasets(cfg: Config, tokenizer=None, row_loader=None) -> dict[str, MermaidDataset]:
    tokenizer = tokenizer or load_tokenizer(cfg.model)
    specials = special_tokens(tokenizer)
    splits, _ = load_examples(cfg.data, row_loader)
    return {s: MermaidDataset(exs, tokenizer, cfg.data, specials, s) for s, exs in splits.items()}


def get_dataloaders(cfg: Config, tokenizer=None, row_loader=None) -> dict[str, DataLoader]:
    """{"train","val","test"} loaders. Val/test are not shuffled, so batch order
    matches ``loader.dataset.examples``."""
    datasets = build_datasets(cfg, tokenizer, row_loader)
    collate = Collator(datasets["train"].specials)
    gen = torch.Generator().manual_seed(cfg.seed)
    return {
        s: DataLoader(ds, batch_size=cfg.train.batch_size, shuffle=(s == "train"),
                      generator=gen if s == "train" else None, collate_fn=collate, num_workers=0)
        for s, ds in datasets.items()
    }
