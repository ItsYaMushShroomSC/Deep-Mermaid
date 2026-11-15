"""Deterministic generation metrics: BLEU, chrF, exact match, type accuracy,
syntax validity, overall and per diagram type.

Pure Python and offline: validity is computed by the caller with
``validate_mermaid`` and passed in. See docs/plans/04-eval-tools.md.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from typing import Optional

import sacrebleu

from deep_mermaid.data.diagram_types import infer_diagram_type
from deep_mermaid.data.preprocess import normalize_code

METRIC_KEYS = ("validity", "ref_validity", "type_acc", "bleu", "chrf", "exact_match")


def exact_match(pred: str, ref: str) -> bool:
    """Equal after the normalization references got in PR 2 (indentation still counts)."""
    return normalize_code(pred) == normalize_code(ref)


def _corpus_bleu(preds: list[str], refs: list[str]) -> float:
    return float(sacrebleu.corpus_bleu(preds, [refs]).score)


def _corpus_chrf(preds: list[str], refs: list[str]) -> float:
    return float(sacrebleu.corpus_chrf(preds, [refs]).score)


def _mean(xs: list[bool]) -> float:
    return sum(xs) / len(xs) if xs else 0.0


def _block(idx: list[int], preds, refs, em, type_ok, pred_valid, ref_valid) -> dict:
    p = [preds[i] for i in idx]
    r = [refs[i] for i in idx]
    out = {
        "n": len(idx),
        "bleu": _corpus_bleu(p, r),
        "chrf": _corpus_chrf(p, r),
        "exact_match": _mean([em[i] for i in idx]),
        "type_acc": _mean([type_ok[i] for i in idx]),
    }
    if pred_valid is not None:
        out["validity"] = _mean([pred_valid[i] for i in idx])
    if ref_valid is not None:
        out["ref_validity"] = _mean([ref_valid[i] for i in idx])
    return out


def compute_metrics(
    preds: list[str],
    refs: list[str],
    ref_types: list[str],
    pred_valid: Optional[list[bool]] = None,
    ref_valid: Optional[list[bool]] = None,
) -> dict:
    """Score predictions against references, overall and per reference diagram type.

    BLEU/chrF are sacrebleu corpus scores (0-100), per type computed over that
    type's subset. exact_match, type_acc, validity, ref_validity are 0-1
    fractions. ``validity`` / ``ref_validity`` appear only when passed.
    """
    n = len(preds)
    for name, xs in (("refs", refs), ("ref_types", ref_types), ("pred_valid", pred_valid),
                     ("ref_valid", ref_valid)):
        if xs is not None and len(xs) != n:
            raise ValueError(f"{name} has {len(xs)} items, preds has {n}")

    pred_types = [infer_diagram_type(p) for p in preds]
    type_ok = [pt == rt for pt, rt in zip(pred_types, ref_types)]
    em = [exact_match(p, r) for p, r in zip(preds, refs)]

    by_type: dict[str, list[int]] = defaultdict(list)
    for i, t in enumerate(ref_types):
        by_type[t].append(i)

    confusion: dict[str, Counter] = defaultdict(Counter)
    for rt, pt in zip(ref_types, pred_types):
        confusion[rt][pt] += 1

    args = (preds, refs, em, type_ok, pred_valid, ref_valid)
    return {
        "overall": _block(list(range(n)), *args),
        "per_type": {t: _block(idx, *args) for t, idx in sorted(by_type.items())},
        "confusion": {rt: dict(c.most_common()) for rt, c in sorted(confusion.items())},
    }


def format_table(metrics: dict) -> str:
    """Per-type rows plus an overall row, for printing."""
    cols = [k for k in METRIC_KEYS if k in metrics["overall"]]
    pct = {"validity", "ref_validity", "type_acc", "exact_match"}
    header = f"{'type':18s}{'n':>6s}" + "".join(f"{c:>14s}" for c in cols)
    rows = [header, "-" * len(header)]

    def row(name: str, m: dict) -> str:
        cells = "".join(f"{100 * m[c]:13.1f}%" if c in pct else f"{m[c]:14.1f}" for c in cols)
        return f"{name:18s}{m['n']:6d}" + cells

    for t, m in metrics["per_type"].items():
        rows.append(row(t, m))
    rows.append("-" * len(header))
    rows.append(row("overall", metrics["overall"]))
    return "\n".join(rows)
