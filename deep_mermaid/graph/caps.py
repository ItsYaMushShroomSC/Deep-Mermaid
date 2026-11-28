"""Part 1's size caps (docs/plans/structured/00-architecture.md §2, §5).

Since dataset v6 (scripts/apply_caps/), no row breaks them: rows over a cap were
dropped instead of skipped at load or cut at the cap.
"""

from __future__ import annotations

from typing import Callable

from deep_mermaid.graph.schema import Graph
from deep_mermaid.graph.vocab import FREE_TEXT

MAX_ENTITIES = 48   # Part 1 has N = 60 query slots, so 12 stay spare
LABEL_CAP = 16      # Qwen tokens per entity/relation label
FREE_TEXT_CAP = 64  # Qwen tokens per free-text attr (class members, ER attributes, gantt timing/title)

CAPS = ("entities", "label", "free_text")


def labels(g: Graph) -> list[str]:
    return [x.label for x in [*g.entities, *g.relations] if x.label]


def free_text(g: Graph) -> list[str]:
    ft = FREE_TEXT.get(g.diagram_type, {})
    vals = [e.attrs.get(k) for e in g.entities for k in ft.get("entity", [])]
    vals += [g.attrs.get(k) for k in ft.get("graph", [])]
    return [v for v in vals if isinstance(v, str) and v]


def over_caps(g: Graph, n_tokens: Callable[[str], int]) -> list[str]:
    """The caps ``g`` breaks, as names from ``CAPS`` (empty when it fits).

    ``n_tokens`` counts Qwen tokens without special tokens, e.g.
    ``lambda s: len(tok(s, add_special_tokens=False)["input_ids"])``.
    """
    out = []
    if len(g.entities) > MAX_ENTITIES:
        out.append("entities")
    if any(n_tokens(s) > LABEL_CAP for s in labels(g)):
        out.append("label")
    if any(n_tokens(s) > FREE_TEXT_CAP for s in free_text(g)):
        out.append("free_text")
    return out
