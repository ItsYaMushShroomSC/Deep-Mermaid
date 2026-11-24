"""Load the HF datasets listed in the config into train/val/test Examples."""

from __future__ import annotations

import logging
from typing import Callable, Optional

from deep_mermaid.config import DataConfig, DatasetSpec
from deep_mermaid.contracts import Example
from deep_mermaid.data.preprocess import build_examples, dedupe, filter_by_type
from deep_mermaid.data.splits import stratified_split

log = logging.getLogger(__name__)

SPLITS = ("train", "val", "test")

# (spec, hf_split_name) -> iterable of row dicts. Swappable in tests.
RowLoader = Callable[[DatasetSpec, str], list[dict]]


def hf_rows(spec: DatasetSpec, hf_split: str) -> list[dict]:
    from datasets import load_dataset

    ds = load_dataset(spec.name, spec.config, split=hf_split, revision=spec.revision)
    return list(ds)


def _prepare(rows, spec: DatasetSpec, data_cfg: DataConfig, drops: dict) -> list[Example]:
    exs = build_examples(rows, spec, data_cfg.strip_init_directives, drops)
    exs = filter_by_type(exs, data_cfg.include_types, data_cfg.exclude_types, drops)
    return dedupe(exs, drops)


def _frozen_split(rows, spec: DatasetSpec, data_cfg: DataConfig, drops: dict) -> dict[str, list[Example]]:
    """Assign rows by their stored split column (PR 1: the split is frozen in the dataset)."""
    groups: dict[str, list[dict]] = {s: [] for s in SPLITS}
    for row in rows:
        s = row.get(spec.split_field)
        if s not in groups:
            raise ValueError(f"{spec.name}: {spec.split_field}={s!r} is not one of {SPLITS}")
        groups[s].append(row)
    parts = {s: _prepare(groups[s], spec, data_cfg, drops) for s in SPLITS}
    seen: dict[str, str] = {}
    for s in SPLITS:
        for ex in parts[s]:
            if seen.setdefault(ex["id"], s) != s:
                raise ValueError(f"{spec.name}: example {ex['id']} is in both {seen[ex['id']]} and {s}")
    return parts


def load_examples(
    data_cfg: DataConfig, row_loader: Optional[RowLoader] = None
) -> tuple[dict[str, list[Example]], dict[str, int]]:
    """Return ({"train","val","test"} -> Examples, drop counts)."""
    if not data_cfg.datasets:
        raise ValueError("data.datasets is empty")
    row_loader = row_loader or hf_rows
    drops: dict[str, int] = {}
    out: dict[str, list[Example]] = {s: [] for s in SPLITS}

    for spec in data_cfg.datasets:
        missing = set(SPLITS) - set(spec.splits)
        if missing:
            raise ValueError(f"{spec.name}: splits is missing {sorted(missing)}")
        if spec.splits["train"] is None:
            raise ValueError(f"{spec.name}: splits.train must name an HF split")
        has_val, has_test = spec.splits["val"] is not None, spec.splits["test"] is not None
        if has_val != has_test:
            raise ValueError(f"{spec.name}: set both val and test splits, or neither (null -> auto split)")

        if spec.split_field:
            if has_val:
                raise ValueError(f"{spec.name}: split_field and HF val/test splits are mutually exclusive")
            parts = _frozen_split(row_loader(spec, spec.splits["train"]), spec, data_cfg, drops)
            for s in SPLITS:
                out[s].extend(parts[s])
        elif has_val:
            for s in SPLITS:
                out[s].extend(_prepare(row_loader(spec, spec.splits[s]), spec, data_cfg, drops))
        else:
            exs = _prepare(row_loader(spec, spec.splits["train"]), spec, data_cfg, drops)
            parts = stratified_split(exs, data_cfg.split_ratios, data_cfg.split_seed)
            for s in SPLITS:
                out[s].extend(parts[s])
        log.info("%s: %s", spec.name, {s: len(v) for s, v in out.items()})
    return out, drops
