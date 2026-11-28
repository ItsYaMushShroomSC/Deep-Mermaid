"""Per-type vocabulary for the structural predictor's classifier heads (plan 002, decisions 16-17).

Built from the train split by scripts/build_graph_vocab.py and stored in
vocab.yaml. Values seen fewer than ``min_count`` times, and values never seen
in train, map to ``other``; the renderer draws ``other`` with a default.
"""

from __future__ import annotations

from collections import Counter
from pathlib import Path

import yaml

from deep_mermaid.graph.schema import Entity, Graph, Relation

OTHER = "other"
DEFAULT_VOCAB = Path(__file__).with_name("vocab.yaml")

# Categorical attributes per type: these get classifier heads and vocab entries.
CATEGORICAL = {
    "flowchart": {"entity": ["shape"], "relation": ["head", "both_ends"], "graph": ["direction"]},
    "stateDiagram": {"entity": ["shape"], "relation": [], "graph": ["direction"]},
    "mindmap": {"entity": ["shape"], "relation": [], "graph": []},
    "sequenceDiagram": {"entity": ["arrow", "block_type"], "relation": [], "graph": ["autonumber"]},
    "classDiagram": {"entity": ["annotation"], "relation": ["card_src", "card_tgt"], "graph": ["direction"]},
    "erDiagram": {"entity": [], "relation": ["card_src", "card_tgt", "identifying"], "graph": ["direction"]},
    "gantt": {"entity": ["done", "active", "crit", "milestone"], "relation": [], "graph": ["dateFormat"]},
}
# Free-text attributes: written by the label decoder (cap 64 tokens, architecture §5), not classified.
FREE_TEXT = {
    "classDiagram": {"entity": ["members"], "graph": []},
    "erDiagram": {"entity": ["attributes"], "graph": []},
    "gantt": {"entity": ["timing"], "graph": ["title", "excludes"]},
}


def _fold(counter: Counter, min_count: int) -> dict:
    out = {k: v for k, v in counter.most_common() if v >= min_count}
    rare = sum(v for v in counter.values() if v < min_count)
    out[OTHER] = rare
    return out


def _fold_kind_attrs(kind_attrs: dict[str, set], kinds: dict) -> dict[str, list[str]]:
    """Attrs per kind, with folded (rare) kinds merged into ``other``, matching the kind head."""
    out: dict[str, set] = {}
    for k, attrs in kind_attrs.items():
        out.setdefault(k if k in kinds and k != OTHER else OTHER, set()).update(attrs)
    return {k: sorted(v) for k, v in sorted(out.items())}


def build_vocab(graphs: list[Graph], min_count: int = 5) -> dict:
    """Count kinds and categorical attr values per diagram type."""
    by_type: dict[str, dict] = {}
    for g in graphs:
        cat = CATEGORICAL.get(g.diagram_type)
        if cat is None:
            continue
        t = by_type.setdefault(g.diagram_type, {
            "graphs": 0, "entity_kinds": Counter(), "relation_kinds": Counter(),
            "entity_attrs": {k: Counter() for k in cat["entity"]},
            "relation_attrs": {k: Counter() for k in cat["relation"]},
            "graph_attrs": {k: Counter() for k in cat["graph"]},
            "entity_kind_attrs": {}, "relation_kind_attrs": {},
        })
        t["graphs"] += 1
        for e in g.entities:
            t["entity_kinds"][e.kind] += 1
            t["entity_kind_attrs"].setdefault(e.kind, set()).update(e.attrs)
            for k in cat["entity"]:
                if k in e.attrs:
                    t["entity_attrs"][k][e.attrs[k]] += 1
        for r in g.relations:
            t["relation_kinds"][r.kind] += 1
            t["relation_kind_attrs"].setdefault(r.kind, set()).update(r.attrs)
            for k in cat["relation"]:
                if k in r.attrs:
                    t["relation_attrs"][k][r.attrs[k]] += 1
        for k in cat["graph"]:
            if k in g.attrs:
                t["graph_attrs"][k][g.attrs[k]] += 1
    out = {}
    for name, t in sorted(by_type.items()):
        ek, rk = _fold(t["entity_kinds"], min_count), _fold(t["relation_kinds"], min_count)
        out[name] = {
            "graphs": t["graphs"],
            "entity_kinds": ek,
            "relation_kinds": rk,
            "entity_attrs": {k: _fold(c, min_count) for k, c in t["entity_attrs"].items()},
            "relation_attrs": {k: _fold(c, min_count) for k, c in t["relation_attrs"].items()},
            "graph_attrs": {k: _fold(c, min_count) for k, c in t["graph_attrs"].items()},
            # Which attrs each kind carries (categorical and free text), so a decoded entity gets the right
            # ones. Keyed like the kind head: rare kinds are under `other`.
            "entity_kind_attrs": _fold_kind_attrs(t["entity_kind_attrs"], ek),
            "relation_kind_attrs": _fold_kind_attrs(t["relation_kind_attrs"], rk),
        }
    return out


def load_vocab(path: str | Path = DEFAULT_VOCAB) -> dict:
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def _map(value, allowed: dict):
    return value if value in allowed and value != OTHER else OTHER


def apply_vocab(g: Graph, vocab: dict) -> Graph:
    """Map kinds and categorical attr values outside the vocab to ``other``."""
    v = vocab["types"].get(g.diagram_type)
    if v is None:
        return g

    def attrs(d: dict, spec: dict) -> dict:
        return {k: (_map(x, spec[k]) if k in spec else x) for k, x in d.items()}

    return Graph(
        g.diagram_type,
        attrs(g.attrs, v["graph_attrs"]),
        [Entity(_map(e.kind, v["entity_kinds"]), e.label, attrs(e.attrs, v["entity_attrs"]), e.id)
         for e in g.entities],
        [Relation(r.src, r.tgt, _map(r.kind, v["relation_kinds"]), r.label, attrs(r.attrs, v["relation_attrs"]))
         for r in g.relations],
    )
