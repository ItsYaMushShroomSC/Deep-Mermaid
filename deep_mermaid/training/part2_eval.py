"""Renderer check during training (docs/plans/structured/006-renderer.md, step 5).

On a val subset, greedy by default:
- code metrics against ``code_renamed`` (validity, BLEU/chrF, exact match), as the baseline
- **faithful**: the graph extracted from the generated code equals the input graph
- the same for the rule-based ``render(graph)`` (``rule_*`` columns, computed once): the bar for
  architecture Q3
"""

from __future__ import annotations

import logging
from typing import Optional

import torch

from deep_mermaid.data.graph_inputs import RenderCollator
from deep_mermaid.data.preprocess import normalize_code
from deep_mermaid.eval.mermaid_validity import DEFAULT_VALIDATOR_DIR, ValidatorError, validate_mermaid
from deep_mermaid.eval.metrics import compute_metrics
from deep_mermaid.graph.schema import Graph, graphs_equal
from deep_mermaid.graph.vocab import apply_vocab

log = logging.getLogger(__name__)

GEN_BATCH_SIZE = 32
N_SAMPLE_ROWS = 10
RULE_KEYS = ("validity", "exact_match", "faithful")
COLUMNS = ("validity", "bleu", "chrf", "exact_match", "faithful", *(f"rule_{k}" for k in RULE_KEYS))
PCT = {"validity", "exact_match", "faithful", *(f"rule_{k}" for k in RULE_KEYS)}


@torch.no_grad()
def render_texts(model, dataset, idx: list[int], tokenizer, *, temperature: float, top_p: Optional[float],
                 max_new_tokens: int, generator: Optional[torch.Generator], device,
                 batch_size: int = GEN_BATCH_SIZE) -> list[str]:
    """Generated code for ``dataset[idx]`` (a RenderDataset, or any items with src_ids/src_slots, plus
    desc_ids for a renderer that reads the description), in order."""
    collate = RenderCollator(dataset.specials)
    out = []
    for start in range(0, len(idx), batch_size):
        items = [dataset[i] for i in idx[start:start + batch_size]]
        src_ids, src_slots, src_mask = (t.to(device) for t in collate.sources(items))
        desc_ids, desc_mask, desc_memory = (None if t is None else t.to(device) for t in collate.descriptions(items))
        ids = model.generate(src_ids, src_slots, src_mask, desc_ids=desc_ids, desc_mask=desc_mask,
                             desc_memory=desc_memory, temperature=temperature, top_p=top_p,
                             max_new_tokens=max_new_tokens, generator=generator)
        out += [normalize_code(tokenizer.decode(row, skip_special_tokens=True)) for row in ids]
    return out


def faithful(codes: list[str], golds: list[Graph], vocab: dict,
             validator_dir=DEFAULT_VALIDATOR_DIR) -> Optional[list[bool]]:
    """Whether each code's extracted graph equals its input graph (rare values as ``other`` on both sides).

    None when the extractor can't run (no Node / validator not installed).
    """
    from deep_mermaid.graph.extract import extract_graphs

    try:
        res = extract_graphs(codes, validator_dir=validator_dir)
    except Exception as e:  # noqa: BLE001 - missing Node or validator: skip the column, don't stop training
        log.warning("renderer check: skipping faithfulness (%s)", e)
        return None
    return [r.graph is not None and graphs_equal(apply_vocab(r.graph, vocab), apply_vocab(g, vocab))[0]
            for r, g in zip(res, golds)]


def score(preds: list[str], refs: list[str], types: list[str], golds: list[Graph], vocab: dict,
          validator_dir=DEFAULT_VALIDATOR_DIR) -> tuple[dict, Optional[list[bool]], Optional[list[bool]]]:
    """compute_metrics() plus a ``faithful`` fraction per block. Returns (metrics, valid, faithful)."""
    try:
        valid = [r.valid for r in validate_mermaid(preds, validator_dir)]
    except ValidatorError as e:
        log.warning("renderer check: skipping validity (%s)", e)
        valid = None
    metrics = compute_metrics(preds, refs, types, pred_valid=valid)
    faith = faithful(preds, golds, vocab, validator_dir)
    if faith is not None:
        _add_fraction(metrics, "faithful", faith, types)
    return metrics, valid, faith


def rule_reference(golds: list[Graph], refs: list[str], types: list[str], vocab: dict,
                   validator_dir=DEFAULT_VALIDATOR_DIR) -> dict:
    """Metrics of the rule-based renderer on the same graphs (what the model sees: rare values as other)."""
    from deep_mermaid.graph.render import render

    codes = []
    for g in golds:
        try:
            codes.append(render(apply_vocab(g, vocab)))
        except Exception as e:  # noqa: BLE001 - one bad graph shouldn't stop the check
            log.warning("rule-based render failed: %s", e)
            codes.append("")
    return score(codes, refs, types, golds, vocab, validator_dir)[0]


def merge_rule(metrics: dict, rule: dict) -> None:
    """Copy the rule-based renderer's numbers into ``metrics`` as rule_* keys."""
    for block, rblock in [(metrics["overall"], rule["overall"]),
                          *((metrics["per_type"][t], m) for t, m in rule["per_type"].items()
                            if t in metrics["per_type"])]:
        for k in RULE_KEYS:
            if k in rblock:
                block[f"rule_{k}"] = rblock[k]


@torch.no_grad()
def render_check(model, dataset, idx: list[int], tokenizer, *, temperature: float, top_p: Optional[float],
                 max_new_tokens_cap: int, seed: int, validator_dir=DEFAULT_VALIDATOR_DIR, device=None,
                 rule: Optional[dict] = None) -> tuple[dict, list[dict]]:
    """Generate for ``dataset[idx]`` (a RenderDataset) and score. ``rule``: rule_reference() of the same rows."""
    device = device or next(model.parameters()).device
    longest = max(len(dataset[i]["tgt_ids"]) for i in idx)
    gen = torch.Generator().manual_seed(seed)
    preds = render_texts(model, dataset, idx, tokenizer, temperature=temperature, top_p=top_p,
                         max_new_tokens=min(max_new_tokens_cap, longest + 16), generator=gen, device=device)
    examples = [dataset.examples[i] for i in idx]
    refs = [ex["code_renamed"] for ex in examples]
    types = [ex["diagram_type"] for ex in examples]
    golds = [Graph.from_json(ex["graph"]) for ex in examples]
    metrics, valid, faith = score(preds, refs, types, golds, model.hv.raw, validator_dir)
    if rule is not None:
        merge_rule(metrics, rule)
    step = max(1, len(idx) // N_SAMPLE_ROWS)
    samples = [{"type": types[j], "reference": refs[j], "prediction": preds[j],
                "valid": None if valid is None else valid[j], "faithful": None if faith is None else faith[j]}
               for j in range(0, len(idx), step)][:N_SAMPLE_ROWS]
    return metrics, samples


def format_render_table(metrics: dict) -> str:
    cols = [c for c in COLUMNS if c in metrics["overall"]]
    header = f"{'type':18s}{'n':>6s}" + "".join(f"{c:>17s}" for c in cols)
    rows = [header, "-" * len(header)]

    def row(name: str, m: dict) -> str:
        cells = "".join((f"{100 * m[c]:16.1f}%" if c in PCT else f"{m[c]:17.1f}") if c in m else f"{'-':>17s}"
                        for c in cols)
        return f"{name:18s}{m['n']:6d}" + cells

    rows += [row(t, m) for t, m in metrics["per_type"].items()]
    rows += ["-" * len(header), row("overall", metrics["overall"])]
    return "\n".join(rows)


def _add_fraction(metrics: dict, key: str, flags: list[bool], types: list[str]) -> None:
    metrics["overall"][key] = sum(flags) / max(len(flags), 1)
    for t, block in metrics["per_type"].items():
        sel = [f for f, ty in zip(flags, types) if ty == t]
        block[key] = sum(sel) / max(len(sel), 1)
