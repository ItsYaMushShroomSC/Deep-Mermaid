"""Frozen-encoder output cache (docs/plans/05-train.md, decision 12).

The encoder is frozen, has no dropout and always sees the same token ids, so
its outputs for the train/val sources are computed once and reused. States
are stored unpadded per example in the encoder's own dtype (bf16 on GPU,
which is lossless because the encoder computes in bf16) and saved under a
name derived from everything that could change them.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
from pathlib import Path

import torch
from torch.utils.data import Dataset

from deep_mermaid.config import Config

log = logging.getLogger(__name__)

BUILD_BATCH_SIZE = 64


def encoder_dtype(encoder) -> torch.dtype:
    return next(encoder.parameters()).dtype


def cache_key(cfg: Config, tokenizer_name: str, dtype: torch.dtype, src_ids_by_split: dict[str, list[list[int]]]) -> str:
    h = hashlib.sha1()
    h.update(json.dumps([cfg.model.encoder_name, str(dtype), tokenizer_name,
                         cfg.data.instruct_prefix, cfg.data.max_src_len]).encode())
    for split in sorted(src_ids_by_split):
        h.update(split.encode())
        for ids in src_ids_by_split[split]:
            h.update(json.dumps(ids).encode())
            h.update(b"\n")
    return h.hexdigest()[:16]


@torch.no_grad()
def _encode_all(encoder, items: list[dict], device, dtype) -> list[torch.Tensor]:
    out = []
    for start in range(0, len(items), BUILD_BATCH_SIZE):
        srcs = [it["src_ids"] for it in items[start:start + BUILD_BATCH_SIZE]]
        S = max(map(len, srcs))
        ids = torch.zeros((len(srcs), S), dtype=torch.long)
        mask = torch.zeros((len(srcs), S), dtype=torch.long)
        for b, s in enumerate(srcs):
            ids[b, : len(s)] = torch.tensor(s)
            mask[b, : len(s)] = 1
        states = encoder(ids.to(device), mask.to(device)).to(dtype).cpu()
        # Causal attention: a real token's state never depends on the right padding after it.
        out += [states[b, : len(s)].clone() for b, s in enumerate(srcs)]
    return out


def build_or_load(encoder, datasets: dict, cfg: Config, tokenizer_name: str, device) -> dict[str, list[torch.Tensor]]:
    """{split: per-example (S_i, H) states} for the given MermaidDatasets, from disk if cached."""
    dtype = encoder_dtype(encoder)
    key = cache_key(cfg, tokenizer_name, dtype, {s: [it["src_ids"] for it in ds] for s, ds in datasets.items()})
    path = Path(cfg.train.encoder_cache_dir) / f"encoder-{key}.pt"
    if path.exists():
        log.info("encoder cache: loading %s", path)
        return torch.load(path)

    log.info("encoder cache: encoding %s sources -> %s",
             " + ".join(f"{len(ds)} {s}" for s, ds in datasets.items()), path)
    was_device = next(encoder.parameters()).device
    encoder.to(device)
    cache = {s: _encode_all(encoder, list(ds), device, dtype) for s, ds in datasets.items()}
    encoder.to(was_device)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    torch.save(cache, tmp)
    os.replace(tmp, path)
    return cache


class CachedDataset(Dataset):
    """A MermaidDataset whose items also carry ``memory``: the cached encoder states."""

    def __init__(self, base, memory: list[torch.Tensor]):
        if len(base) != len(memory):
            raise ValueError(f"cache has {len(memory)} entries for {len(base)} examples")
        self.base, self.memory = base, memory
        self.examples, self.specials, self.split = base.examples, base.specials, base.split

    def __len__(self) -> int:
        return len(self.base)

    def __getitem__(self, i: int) -> dict:
        return {**self.base[i], "memory": self.memory[i]}
