"""Agreement between judge scores and human scores (the human labels come in PR 6)."""

from __future__ import annotations

import math
from typing import Optional


def _ranks(xs: list[float]) -> list[float]:
    """1-based ranks; tied values share the average of their ranks."""
    order = sorted(range(len(xs)), key=lambda i: xs[i])
    ranks = [0.0] * len(xs)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and xs[order[j + 1]] == xs[order[i]]:
            j += 1
        avg = (i + j) / 2 + 1
        for k in range(i, j + 1):
            ranks[order[k]] = avg
        i = j + 1
    return ranks


def spearman(a: list[float], b: list[float]) -> Optional[float]:
    """Spearman rank correlation (Pearson on tie-averaged ranks). None if undefined."""
    if len(a) != len(b):
        raise ValueError(f"lengths differ: {len(a)} vs {len(b)}")
    if len(a) < 2:
        return None
    ra, rb = _ranks(a), _ranks(b)
    ma, mb = sum(ra) / len(ra), sum(rb) / len(rb)
    cov = sum((x - ma) * (y - mb) for x, y in zip(ra, rb))
    va = sum((x - ma) ** 2 for x in ra)
    vb = sum((y - mb) ** 2 for y in rb)
    if va == 0 or vb == 0:
        return None  # one side is constant
    return cov / math.sqrt(va * vb)


def agreement(judge_scores: list[int], human_scores: list[int]) -> dict:
    """{"n", "spearman", "within_1", "exact"} for paired 1-5 scores."""
    if len(judge_scores) != len(human_scores):
        raise ValueError(f"lengths differ: {len(judge_scores)} vs {len(human_scores)}")
    n = len(judge_scores)
    diffs = [abs(j - h) for j, h in zip(judge_scores, human_scores)]
    return {
        "n": n,
        "spearman": spearman(judge_scores, human_scores),
        "within_1": sum(d <= 1 for d in diffs) / n if n else None,
        "exact": sum(d == 0 for d in diffs) / n if n else None,
    }
