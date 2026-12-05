"""The typed graph shared by every diagram type (docs/plans/structured/00-architecture.md §3).

Relations refer to entities by index. ``Entity.id`` is the Mermaid ID the entity
came from: kept for debugging and ID renaming, never predicted, and ignored by
``graphs_equal``.
"""

from __future__ import annotations

import html
import json
import re
from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass
class Entity:
    kind: str
    label: str = ""
    attrs: dict[str, Any] = field(default_factory=dict)
    id: str | None = None


@dataclass
class Relation:
    src: int
    tgt: int
    kind: str
    label: str = ""
    attrs: dict[str, Any] = field(default_factory=dict)


@dataclass
class Graph:
    diagram_type: str
    attrs: dict[str, Any] = field(default_factory=dict)
    entities: list[Entity] = field(default_factory=list)
    relations: list[Relation] = field(default_factory=list)

    def to_dict(self) -> dict:
        return asdict(self)

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), ensure_ascii=False, sort_keys=True)

    @classmethod
    def from_dict(cls, d: dict) -> "Graph":
        return cls(
            diagram_type=d["diagram_type"],
            attrs=dict(d.get("attrs", {})),
            entities=[Entity(**e) for e in d.get("entities", [])],
            relations=[Relation(**r) for r in d.get("relations", [])],
        )

    @classmethod
    def from_json(cls, s: str) -> "Graph":
        return cls.from_dict(json.loads(s))

    def without_relations(self) -> "Graph":
        """The same entities and graph attrs with no relations (ablation A3, plan 008)."""
        return Graph(self.diagram_type, dict(self.attrs), [Entity(e.kind, e.label, dict(e.attrs)) for e in self.entities], [])


_BR = re.compile(r"<br\s*/?>", re.IGNORECASE)
_WS = re.compile(r"[ \t\r\n]+")


def normalize_label(s: str) -> str:
    """Label form used for comparison and ordering: HTML entities decoded,
    ``<br/>`` variants unified, whitespace collapsed and trimmed."""
    s = _BR.sub("<br>", html.unescape(s or ""))
    return _WS.sub(" ", s).strip()


def _norm_attrs(attrs: dict) -> dict:
    """String attrs (free text such as class members) compared like labels."""
    return {k: normalize_label(v) if isinstance(v, str) else v for k, v in attrs.items()}


def _attrs_key(attrs: dict) -> str:
    return json.dumps(_norm_attrs(attrs), sort_keys=True, ensure_ascii=False)


def graphs_equal(a: Graph, b: Graph) -> tuple[bool, str | None]:
    """Compare two graphs after canonical ordering, ignoring entity IDs.

    Returns ``(True, None)`` or ``(False, first difference)``.
    """
    from deep_mermaid.graph.canonical import canonicalize  # avoid an import cycle

    if a.diagram_type != b.diagram_type:
        return False, f"diagram_type: {a.diagram_type!r} != {b.diagram_type!r}"
    if _norm_attrs(a.attrs) != _norm_attrs(b.attrs):
        return False, f"graph attrs: {a.attrs} != {b.attrs}"
    if len(a.entities) != len(b.entities):
        return False, f"entity count: {len(a.entities)} != {len(b.entities)}"
    ca, cb = canonicalize(a), canonicalize(b)
    for i, (x, y) in enumerate(zip(ca.entities, cb.entities)):
        if x.kind != y.kind:
            return False, f"entity {i} kind: {x.kind!r} != {y.kind!r}"
        if normalize_label(x.label) != normalize_label(y.label):
            return False, f"entity {i} label: {x.label!r} != {y.label!r}"
        if _norm_attrs(x.attrs) != _norm_attrs(y.attrs):
            return False, f"entity {i} attrs: {x.attrs} != {y.attrs}"

    def rels(g: Graph) -> list[tuple]:
        return sorted((r.src, r.tgt, r.kind, normalize_label(r.label), _attrs_key(r.attrs)) for r in g.relations)

    ra, rb = rels(ca), rels(cb)
    if len(ra) != len(rb):
        return False, f"relation count: {len(ra)} != {len(rb)}"
    for x, y in zip(ra, rb):
        if x != y:
            return False, f"relation: {x} != {y}"
    return True, None
