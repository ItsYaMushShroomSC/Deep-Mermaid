"""Index spaces for Part 1's classifier heads (docs/plans/structured/005-part1-predictor.md).

Each head covers the union of every diagram type's values in ``vocab.yaml``,
plus a per-type mask of the values valid for that type. Heads with the same
attr name in several types (e.g. ``shape``) share one index space. ``other``
is always valid, so unseen values in val/test still have a target. The
relation-kind head has ``none`` (no relation) at index 0.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import torch

from deep_mermaid.graph.vocab import FREE_TEXT, OTHER, load_vocab

NONE = "none"  # relation-kind class for "no relation"
LABEL, REL_LABEL = "label", "relation_label"


@dataclass
class Head:
    values: list  # index -> value (str or bool)
    masks: dict[str, torch.Tensor]  # diagram type -> (len(values),) bool

    def __post_init__(self):
        self.index = {_key(v): i for i, v in enumerate(self.values)}

    def __len__(self) -> int:
        return len(self.values)

    def id(self, value) -> int:
        """Index of ``value``, or of ``other`` when the value isn't in the head."""
        return self.index.get(_key(value), self.index[_key(OTHER)])


def _key(v):
    return (type(v).__name__, v)  # keeps True and "True" apart


def _union(per_type: dict[str, list], types: list[str], first: list | None = None) -> Head:
    values = list(first or [])
    seen = {_key(v) for v in values}
    for t in types:
        for v in per_type.get(t, []):
            if _key(v) not in seen:
                seen.add(_key(v))
                values.append(v)
    if _key(OTHER) not in seen:
        values.append(OTHER)
    idx = {_key(v): i for i, v in enumerate(values)}
    masks = {}
    for t in types:
        m = torch.zeros(len(values), dtype=torch.bool)
        for v in [*(first or []), *per_type.get(t, []), OTHER]:
            m[idx[_key(v)]] = True
        masks[t] = m
    return Head(values, masks)


def label_fields(types: list[str]) -> list[str]:
    """Label-decoder fields from the code's FREE_TEXT: label, relation_label, then free-text attrs."""
    free = [n for t in types for part in ("entity", "graph") for n in FREE_TEXT.get(t, {}).get(part, [])]
    return [LABEL, REL_LABEL, *dict.fromkeys(free)]


@dataclass
class HeadVocab:
    types: list[str]  # diagram types, index = type id
    entity_kind: Head
    relation_kind: Head  # index 0 = none
    entity_attrs: dict[str, Head]
    relation_attrs: dict[str, Head]
    graph_attrs: dict[str, Head]
    fields: list[str]  # label-decoder fields: label, relation_label, then free-text attrs
    entity_kind_attrs: dict[str, dict[str, list[str]]] = field(default_factory=dict)  # type -> kind -> attrs
    relation_kind_attrs: dict[str, dict[str, list[str]]] = field(default_factory=dict)
    raw: dict = field(default_factory=dict)  # the vocab.yaml content, for checkpoints

    def type_id(self, t: str) -> int:
        return self.types.index(t)

    def field_id(self, name: str) -> int:
        return self.fields.index(name)

    def entity_text_fields(self, t: str) -> list[str]:
        return FREE_TEXT.get(t, {}).get("entity", [])

    def graph_text_fields(self, t: str) -> list[str]:
        return FREE_TEXT.get(t, {}).get("graph", [])

    def stacked_masks(self, head: Head) -> torch.Tensor:
        """(n_types, len(head)) bool, rows in ``types`` order."""
        return torch.stack([head.masks[t] for t in self.types])

    @classmethod
    def from_vocab(cls, vocab: dict) -> "HeadVocab":
        tv = vocab["types"]
        types = sorted(tv)

        def keys(section: str, name: str | None = None) -> dict[str, list]:
            out = {}
            for t, v in tv.items():
                d = v[section] if name is None else v[section].get(name)
                if d is not None:
                    out[t] = [k for k in d if k != OTHER]
            return out

        def attr_heads(section: str) -> dict[str, Head]:
            names = sorted({n for v in tv.values() for n in v[section]})
            return {n: _union(keys(section, n), types) for n in names}

        fields = label_fields(types)
        if "label_fields" in vocab:  # saved with the vocab (and so with every checkpoint): ids stay fixed
            saved = list(vocab["label_fields"])
            missing = [f for f in fields if f not in saved]
            if missing:
                raise ValueError(f"free-text fields {missing} are not in this vocab's label_fields {saved}; "
                                 "a model trained with it can't write them (rebuild the vocab and retrain)")
            fields = saved
        vocab = {**vocab, "label_fields": fields}
        return cls(
            types=types,
            entity_kind=_union(keys("entity_kinds"), types),
            relation_kind=_union(keys("relation_kinds"), types, first=[NONE]),
            entity_attrs=attr_heads("entity_attrs"),
            relation_attrs=attr_heads("relation_attrs"),
            graph_attrs=attr_heads("graph_attrs"),
            fields=fields,
            entity_kind_attrs={t: v.get("entity_kind_attrs", {}) for t, v in tv.items()},
            relation_kind_attrs={t: v.get("relation_kind_attrs", {}) for t, v in tv.items()},
            raw=vocab,
        )

    @classmethod
    def load(cls, path: str | Path) -> "HeadVocab":
        return cls.from_vocab(load_vocab(path))
