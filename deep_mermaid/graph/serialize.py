"""A typed graph as the renderer's input sequence (docs/plans/structured/006-renderer.md).

    <type:flowchart> <g:direction=TD>
    <n0> <kind:node> <e:shape=rect> Service A <rel:solid> <n1> <r:head=arrow> <r:both_ends=False>
    <n1> <kind:node> <e:shape=diamond> Ready? <rel:solid> <n3> ... <lbl> Yes
    ...

- Structural markers are new tokens after the Qwen vocab (decision 1), built from
  ``vocab.yaml``: one per diagram type, slot, kind, field and categorical value.
- Labels and free-text attrs are Qwen tokens, so the decoder can copy them.
- Each relation is written inside its source entity's block (decision 2): the source
  is the block itself, so a relation costs 2 tokens plus its attrs and label.
- Every token gets a slot id: 0 for graph-level tokens, ``i + 1`` for entity ``i``'s
  block (its outgoing relations included), and ``j + 1`` for a target token ``<n_j>``.
- Kinds and categorical values outside the vocab become that head's ``other`` token,
  as in Part 1.
"""

from __future__ import annotations

from typing import Callable

from deep_mermaid.graph.head_vocab import NONE, Head, HeadVocab, _key
from deep_mermaid.graph.schema import Graph

Tokenize = Callable[[str], list[int]]  # text -> Qwen token ids, no special tokens

LBL = "<lbl>"  # relation label follows


class SerializeError(ValueError):
    pass


class GraphTokens:
    """The structural tokens, with ids ``base_vocab + k`` (after the Qwen vocab)."""

    def __init__(self, hv: HeadVocab, base_vocab: int, max_slots: int = 60):
        self.hv, self.base_vocab, self.max_slots = hv, base_vocab, max_slots
        self.names: list[str] = []
        self._ids: dict[tuple, int] = {}

        def add(key: tuple, name: str) -> None:
            self._ids[key] = base_vocab + len(self.names)
            self.names.append(name)

        for t in hv.types:
            add(("type", t), f"<type:{t}>")
        for i in range(max_slots):
            add(("slot", i), f"<n{i}>")
        add(("lbl",), LBL)
        for v in hv.entity_kind.values:
            add(("kind", _key(v)), f"<kind:{v}>")
        for v in hv.relation_kind.values:
            if v != NONE:
                add(("rel", _key(v)), f"<rel:{v}>")
        for section, prefix, heads in (("ent", "e", hv.entity_attrs), ("rel_attr", "r", hv.relation_attrs),
                                       ("graph", "g", hv.graph_attrs)):
            for name, head in sorted(heads.items()):
                for v in head.values:
                    add((section, name, _key(v)), f"<{prefix}:{name}={v}>")
        for name in hv.fields[2:]:  # free-text fields (label and relation_label have no marker)
            add(("field", name), f"<f:{name}>")

    def __len__(self) -> int:
        return len(self.names)

    def id(self, *key) -> int:
        return self._ids[key]

    def name(self, token_id: int) -> str:
        return self.names[token_id - self.base_vocab]

    def _value(self, section: str, name: str, head: Head, value) -> int:
        return self._ids[(section, name, _key(head.values[head.id(value)]))]  # unknown -> other

    def _attrs(self, section: str, heads: dict[str, Head], attrs: dict, tokenize: Tokenize) -> list[int]:
        """Categorical attrs as one token each, then free-text attrs as <f:name> + text; sorted by name."""
        cat, text = [], []
        for name in sorted(attrs):
            if name in heads:
                cat.append(self._value(section, name, heads[name], attrs[name]))
            elif ("field", name) in self._ids:
                text += [self._ids[("field", name)], *tokenize(str(attrs[name]))]
            else:
                raise SerializeError(f"attr {name!r} is neither categorical nor free text in the vocab")
        return cat + text

    def serialize(self, g: Graph, tokenize: Tokenize) -> tuple[list[int], list[int]]:
        """(token ids, slot ids) for any Graph, gold or predicted. Entities must be in canonical order."""
        hv = self.hv
        if g.diagram_type not in hv.types:
            raise SerializeError(f"diagram type {g.diagram_type!r} is not in the vocab")
        n = len(g.entities)
        if n > self.max_slots:
            raise SerializeError(f"{n} entities, more than the {self.max_slots} slots")
        out: dict[int, list] = {i: [] for i in range(n)}
        for r in g.relations:
            if not (0 <= r.src < n and 0 <= r.tgt < n):
                raise SerializeError(f"relation {r.src}->{r.tgt} points outside the {n} entities")
            out[r.src].append(r)

        ids = [self.id("type", g.diagram_type), *self._attrs("graph", hv.graph_attrs, g.attrs, tokenize)]
        slots = [0] * len(ids)
        for i, e in enumerate(g.entities):
            block = [self.id("slot", i), self._ids[("kind", _key(hv.entity_kind.values[hv.entity_kind.id(e.kind)]))]]
            block += self._attrs("ent", hv.entity_attrs, e.attrs, tokenize)
            # label after the categorical attrs: free-text attrs start with a marker, so it ends unambiguously
            n_cat = sum(1 for a in e.attrs if a in hv.entity_attrs)
            block[2 + n_cat:2 + n_cat] = tokenize(e.label) if e.label else []
            bslots = [i + 1] * len(block)
            for r in sorted(out[i], key=lambda r: (r.tgt, r.kind)):
                kind = hv.relation_kind.values[hv.relation_kind.id(r.kind)]
                if kind == NONE:  # a predicted relation can't be "none"; keep it drawable anyway
                    kind = "other"
                rel = [self._ids[("rel", _key(kind))], self.id("slot", r.tgt)]
                rel += self._attrs("rel_attr", hv.relation_attrs, r.attrs, tokenize)
                if r.label:
                    rel += [self.id("lbl"), *tokenize(r.label)]
                block += rel
                bslots += [i + 1, r.tgt + 1] + [i + 1] * (len(rel) - 2)
            ids += block
            slots += bslots
        return ids, slots

    def describe(self, ids: list[int], decode: Callable[[list[int]], str]) -> str:
        """Readable form of a serialized graph, for debugging and tests."""
        parts, text = [], []
        for t in ids:
            if t >= self.base_vocab:
                if text:
                    parts.append(decode(text))
                    text = []
                parts.append(self.name(t))
            else:
                text.append(t)
        if text:
            parts.append(decode(text))
        return " ".join(parts)
