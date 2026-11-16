"""Validation loss and the periodic generation check (docs/plans/05-train.md, decisions 4 and 6)."""

from __future__ import annotations

import logging
import math
import random
from collections import defaultdict
from typing import Optional

import torch

from deep_mermaid.config import GenerationConfig
from deep_mermaid.contracts import IGNORE_INDEX
from deep_mermaid.data.collate import Collator
from deep_mermaid.data.preprocess import normalize_code
from deep_mermaid.eval.mermaid_validity import DEFAULT_VALIDATOR_DIR, ValidatorError, validate_mermaid
from deep_mermaid.eval.metrics import compute_metrics

log = logging.getLogger(__name__)

GEN_BATCH_SIZE = 32
N_SAMPLE_ROWS = 10
MIN_PER_TYPE = 5


@torch.no_grad()
def val_loss(model, loader, accelerator=None) -> dict:
    """Token-weighted mean cross-entropy over the whole loader, summed across processes."""
    was_training = model.training
    model.eval()
    total, n_tok = 0.0, 0  # Python floats (double precision); MPS has no float64 tensors
    try:
        for batch in loader:
            k = int((batch.labels != IGNORE_INDEX).sum())
            total += model(batch).loss.item() * k
            n_tok += k
    finally:
        model.train(was_training)
    if accelerator is not None and accelerator.num_processes > 1:
        sums = accelerator.reduce(torch.tensor([total, float(n_tok)], device=accelerator.device), reduction="sum")
        total, n_tok = sums[0].item(), int(sums[1].item())
    loss = total / n_tok
    return {"loss": loss, "ppl": math.exp(min(loss, 50.0)), "n_tokens": n_tok}


def pick_gen_subset(examples: list[dict], n: int, seed: int) -> list[int]:
    """About ``n`` indices, proportional to diagram type with at least 5 per type. Deterministic."""
    by_type: dict[str, list[int]] = defaultdict(list)
    for i, ex in enumerate(examples):
        by_type[ex["diagram_type"]].append(i)
    if n >= len(examples):
        return list(range(len(examples)))
    picked = []
    for t in sorted(by_type):
        idx = by_type[t]
        k = min(len(idx), max(MIN_PER_TYPE, round(n * len(idx) / len(examples))))
        picked += random.Random(f"{seed}:{t}").sample(idx, k)
    return sorted(picked)


@torch.no_grad()
def generate_texts(model, dataset, idx: list[int], tokenizer, *, temperature: float, top_p: Optional[float],
                   max_new_tokens: int, generator: torch.Generator, device,
                   batch_size: int = GEN_BATCH_SIZE) -> list[str]:
    """Decode predictions for ``dataset[idx]`` (in order), normalized like the references."""
    collate = Collator(dataset.specials)
    preds = []
    for start in range(0, len(idx), batch_size):
        items = [{k: v for k, v in dataset[i].items() if k != "memory"} for i in idx[start:start + batch_size]]
        batch = collate(items).to(device)
        ids = model.generate(batch.src_ids, batch.src_mask, temperature=temperature, top_p=top_p,
                             max_new_tokens=max_new_tokens, generator=generator)
        preds += [normalize_code(tokenizer.decode(row, skip_special_tokens=True)) for row in ids]
    return preds


@torch.no_grad()
def gen_eval(model, dataset, idx: list[int], tokenizer, gen_cfg: GenerationConfig, *,
             temperature: Optional[float] = None, max_new_tokens: Optional[int] = None,
             validator_dir: str = DEFAULT_VALIDATOR_DIR, device=None) -> tuple[dict, list[dict]]:
    """Generate for ``dataset[idx]`` and score with PR 4's metrics.

    ``dataset`` is a MermaidDataset (uncached: generate() runs the real encoder).
    Returns (compute_metrics() output, sample rows for a table).
    """
    device = device or next(model.parameters()).device
    temperature = gen_cfg.temperature if temperature is None else temperature
    if max_new_tokens is None:  # longest reference in the subset + 16, capped by the config
        longest = max(len(dataset[i]["tgt_ids"]) for i in idx)
        max_new_tokens = min(gen_cfg.max_new_tokens, longest + 16)
    gen = torch.Generator().manual_seed(gen_cfg.seed)  # CPU generator: same samples on any device
    preds = generate_texts(model, dataset, idx, tokenizer, temperature=temperature, top_p=gen_cfg.top_p,
                           max_new_tokens=max_new_tokens, generator=gen, device=device)

    examples = [dataset.examples[i] for i in idx]
    refs = [ex["code"] for ex in examples]
    types = [ex["diagram_type"] for ex in examples]
    try:
        pred_valid = [r.valid for r in validate_mermaid(preds, validator_dir)]
    except ValidatorError as e:
        log.warning("generation check: skipping validity (%s)", e)
        pred_valid = None
    metrics = compute_metrics(preds, refs, types, pred_valid=pred_valid)

    step = max(1, len(idx) // N_SAMPLE_ROWS)
    samples = [{"type": types[j], "prompt": examples[j]["text"], "reference": refs[j], "prediction": preds[j],
                "valid": None if pred_valid is None else pred_valid[j]}
               for j in range(0, len(idx), step)][:N_SAMPLE_ROWS]
    return metrics, samples
