"""Frozen-encoder embeddings of gold labels, for Part 1's matching cost and label-cosine loss.

Each label goes through the frozen Qwen3-Embedding encoder without the
instruct prefix; the embedding is the last token's state (Qwen3-Embedding's
pooling: attention is causal, so only the last token has read the whole
label), L2-normalized. Computed once and saved next to the encoder cache under
a name derived from the encoder and the label set.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
from pathlib import Path

import torch
import torch.nn.functional as F

log = logging.getLogger(__name__)

BUILD_BATCH_SIZE = 256


@torch.no_grad()
def embed_labels(encoder, tokenizer, labels: list[str], device, batch_size: int = BUILD_BATCH_SIZE) -> torch.Tensor:
    """(len(labels), H) float32, L2-normalized."""
    out = []
    for start in range(0, len(labels), batch_size):
        ids = [tokenizer(s)["input_ids"] for s in labels[start:start + batch_size]]  # keeps the trailing EOS
        L = max(map(len, ids))
        src = torch.zeros((len(ids), L), dtype=torch.long)
        mask = torch.zeros((len(ids), L), dtype=torch.long)
        for b, x in enumerate(ids):
            src[b, : len(x)] = torch.tensor(x)
            mask[b, : len(x)] = 1
        states = encoder(src.to(device), mask.to(device))  # (b, L, H); right padding never leaks (causal)
        last = states[torch.arange(len(ids)), mask.sum(1).to(device) - 1]
        out.append(F.normalize(last.float(), dim=-1).cpu())
    return torch.cat(out) if out else torch.zeros((0, encoder.hidden_size))


def build_or_load(encoder, tokenizer, labels: list[str], encoder_name: str, cache_dir: str | Path,
                  device) -> tuple[torch.Tensor, dict[str, int]]:
    """(table, index) with ``table[index[label]]`` the embedding of ``label``."""
    labels = sorted(set(labels))
    h = hashlib.sha1(json.dumps([encoder_name, getattr(tokenizer, "name_or_path", type(tokenizer).__name__),
                                 labels]).encode()).hexdigest()[:16]
    path = Path(cache_dir) / f"labels-{h}.pt"
    if path.exists():
        log.info("label cache: loading %s", path)
        table = torch.load(path)
    else:
        log.info("label cache: embedding %d labels -> %s", len(labels), path)
        was = next(encoder.parameters()).device
        encoder.to(device)
        table = embed_labels(encoder, tokenizer, labels, device)
        encoder.to(was)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp")
        torch.save(table, tmp)
        os.replace(tmp, path)
    return table, {s: i for i, s in enumerate(labels)}
