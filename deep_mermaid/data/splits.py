"""Seeded train/val/test split, stratified by diagram type."""

from __future__ import annotations

import random
from collections import defaultdict

from deep_mermaid.contracts import Example


def stratified_split(
    examples: list[Example], ratios: tuple[float, float, float], seed: int
) -> dict[str, list[Example]]:
    """Split each diagram type by ``ratios`` (train, val, test).

    Deterministic for a given seed and input order. Any type with >= 3
    examples gets at least one example in each of val and test.
    Pass ``data.split_seed`` here, not the training seed.

    Each type is shuffled with its own RNG seeded from (seed, type), so adding
    or removing a type (e.g. via include_types) never changes another type's split.
    """
    if len(ratios) != 3 or any(r < 0 for r in ratios) or abs(sum(ratios) - 1.0) > 1e-6:
        raise ValueError(f"split ratios must be 3 non-negative numbers summing to 1, got {ratios}")
    groups: dict[str, list[Example]] = defaultdict(list)
    for ex in examples:
        groups[ex["diagram_type"]].append(ex)

    out: dict[str, list[Example]] = {"train": [], "val": [], "test": []}
    for dtype in sorted(groups):
        items = list(groups[dtype])
        random.Random(f"{seed}:{dtype}").shuffle(items)
        n = len(items)
        n_val = round(n * ratios[1])
        n_test = round(n * ratios[2])
        if n >= 3:
            n_val = max(n_val, 1) if ratios[1] > 0 else 0
            n_test = max(n_test, 1) if ratios[2] > 0 else 0
        n_val = min(n_val, n)
        n_test = min(n_test, n - n_val)
        out["val"].extend(items[:n_val])
        out["test"].extend(items[n_val:n_val + n_test])
        out["train"].extend(items[n_val + n_test:])
    return out
