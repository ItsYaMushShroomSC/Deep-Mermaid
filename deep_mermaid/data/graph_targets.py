"""Gold graphs as Part 1 training targets (docs/plans/structured/005-part1-predictor.md, step 2).

``build_target`` turns one gold ``Graph`` into per-head ids and label-decoder
token sequences. ``GraphDataset`` adds a target to every item of a (cached)
MermaidDataset, and ``GraphCollator`` packs a batch into a flat ``GraphBatch``:
entities and relations of all examples are concatenated, with per-example
counts, so matching can slice them back.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field, fields
from typing import Callable, Optional

import torch
from torch.utils.data import Dataset

from deep_mermaid.contracts import IGNORE_INDEX
from deep_mermaid.data.collate import pad_sources
from deep_mermaid.data.dataset import SpecialTokens
from deep_mermaid.graph.caps import FREE_TEXT_CAP, LABEL_CAP, MAX_ENTITIES
from deep_mermaid.graph.head_vocab import LABEL, REL_LABEL, HeadVocab
from deep_mermaid.graph.schema import Graph
from deep_mermaid.graph.vocab import apply_vocab

log = logging.getLogger(__name__)

Tokenize = Callable[[str], list[int]]  # text -> token ids, no special tokens


class GraphTargetError(ValueError):
    pass


@dataclass
class GraphTarget:
    type_id: int
    kind: list[int]  # (n,)
    ent_attrs: dict[str, list[int]]  # name -> (n,), IGNORE_INDEX where the entity has no such attr
    labels: list[str]  # (n,) raw entity labels ("" = no label)
    ent_text: list[tuple[int, int, list[int]]]  # (entity, field id, tokens): labels and free-text attrs
    rel_src: list[int]
    rel_tgt: list[int]
    rel_kind: list[int]
    rel_attrs: dict[str, list[int]]  # name -> (m,)
    rel_text: list[tuple[int, int, list[int]]]  # (relation, field id, tokens) for labelled relations
    graph_attrs: dict[str, int]  # name -> id, IGNORE_INDEX when absent
    graph_text: list[tuple[int, list[int]]]  # (field id, tokens)
    rel_labels: list[str] = field(default_factory=list)  # (m,) raw relation labels ("" = no label)

    @property
    def n_entities(self) -> int:
        return len(self.kind)


def build_target(graph: Graph, hv: HeadVocab, tokenize: Tokenize) -> GraphTarget:
    """Raises GraphTargetError when the graph breaks Part 1's assumptions (caps, one relation per pair)."""
    t = graph.diagram_type
    if t not in hv.types:
        raise GraphTargetError(f"diagram type {t!r} is not in the vocab")
    if len(graph.entities) > MAX_ENTITIES:
        raise GraphTargetError(f"{len(graph.entities)} entities > cap {MAX_ENTITIES}")
    g = apply_vocab(graph, hv.raw)

    def toks(s: str, cap: int, what: str) -> list[int]:
        ids = tokenize(s)
        if len(ids) > cap:
            raise GraphTargetError(f"{what} has {len(ids)} tokens > cap {cap}: {s[:40]!r}")
        return ids

    ent_text: list[tuple[int, int, list[int]]] = []
    for i, e in enumerate(g.entities):
        if e.label:
            ent_text.append((i, hv.field_id(LABEL), toks(e.label, LABEL_CAP, "label")))
        for f in hv.entity_text_fields(t):
            v = e.attrs.get(f)
            if isinstance(v, str):
                ent_text.append((i, hv.field_id(f), toks(v, FREE_TEXT_CAP, f)))

    pairs = set()
    n = len(g.entities)
    for r in g.relations:
        if not (0 <= r.src < n and 0 <= r.tgt < n):
            raise GraphTargetError(f"relation {r.src}->{r.tgt} points outside {n} entities")
        if (r.src, r.tgt) in pairs:
            raise GraphTargetError(f"two relations between the same ordered pair {r.src}->{r.tgt}")
        pairs.add((r.src, r.tgt))

    def attr_ids(items, heads) -> dict[str, list[int]]:
        return {name: [h.id(x.attrs[name]) if name in x.attrs else IGNORE_INDEX for x in items]
                for name, h in heads.items()}

    graph_text = []
    for f in hv.graph_text_fields(t):
        v = g.attrs.get(f)
        if isinstance(v, str):
            graph_text.append((hv.field_id(f), toks(v, FREE_TEXT_CAP, f)))

    return GraphTarget(
        type_id=hv.type_id(t),
        kind=[hv.entity_kind.id(e.kind) for e in g.entities],
        ent_attrs=attr_ids(g.entities, hv.entity_attrs),
        labels=[e.label for e in g.entities],
        ent_text=ent_text,
        rel_src=[r.src for r in g.relations],
        rel_tgt=[r.tgt for r in g.relations],
        rel_kind=[hv.relation_kind.id(r.kind) for r in g.relations],
        rel_attrs=attr_ids(g.relations, hv.relation_attrs),
        rel_text=[(k, hv.field_id(REL_LABEL), toks(r.label, LABEL_CAP, "relation label"))
                  for k, r in enumerate(g.relations) if r.label],
        graph_attrs={name: h.id(g.attrs[name]) if name in g.attrs else IGNORE_INDEX
                     for name, h in hv.graph_attrs.items()},
        graph_text=graph_text,
        rel_labels=[r.label for r in g.relations],
    )


def qwen_tokenize(tokenizer) -> Tokenize:
    return lambda s: tokenizer(s, add_special_tokens=False)["input_ids"]


class GraphDataset(Dataset):
    """Items of ``base`` (a MermaidDataset or CachedDataset) plus their graph ``target``.

    Every example must carry a ``graph`` (dataset spec ``graph_field``); a graph
    that breaks Part 1's assumptions raises, since v6+ data never should.
    """

    def __init__(self, base, hv: HeadVocab, tokenize: Tokenize):
        self.base, self.hv = base, hv
        self.examples, self.specials, self.split = base.examples, base.specials, base.split
        self.targets = []
        for ex in base.examples:
            if not ex.get("graph"):
                raise GraphTargetError(f"example {ex['id']} has no graph; set the dataset's graph_field")
            try:
                self.targets.append(build_target(Graph.from_json(ex["graph"]), hv, tokenize))
            except GraphTargetError as e:
                raise GraphTargetError(f"example {ex['id']}: {e}") from e

    def __len__(self) -> int:
        return len(self.base)

    def __getitem__(self, i: int) -> dict:
        return {**self.base[i], "target": self.targets[i]}

    def all_labels(self) -> list[str]:
        """Every distinct non-empty entity and relation label, for the label-embedding cache."""
        return sorted({lbl for t in self.targets for lbl in (*t.labels, *t.rel_labels) if lbl})


# --- batching ------------------------------------------------------------------------


@dataclass
class TextBatch:
    """Label-decoder targets. Position 0 is the prefix (slot vector + field embedding)."""

    owner: torch.Tensor  # (M,) global entity / relation index, or batch index for graph text
    field: torch.Tensor  # (M,)
    tokens_in: torch.Tensor  # (M, L) [pad, t1 .. tk, pad ...]
    labels: torch.Tensor  # (M, L) [t1 .. tk, eos, IGNORE ...]

    def __len__(self) -> int:
        return self.owner.shape[0]


def _text_batch(rows: list[tuple[int, int, list[int]]], pad_id: int, eos_id: int) -> TextBatch:
    L = max((len(t) for _, _, t in rows), default=0) + 1
    M = len(rows)
    tokens_in = torch.full((M, L), pad_id, dtype=torch.long)
    labels = torch.full((M, L), IGNORE_INDEX, dtype=torch.long)
    for m, (_, _, t) in enumerate(rows):
        tokens_in[m, 1: len(t) + 1] = torch.tensor(t, dtype=torch.long)
        labels[m, : len(t) + 1] = torch.tensor([*t, eos_id], dtype=torch.long)
    return TextBatch(owner=torch.tensor([r[0] for r in rows], dtype=torch.long),
                     field=torch.tensor([r[1] for r in rows], dtype=torch.long),
                     tokens_in=tokens_in, labels=labels)


@dataclass
class GraphBatch:
    src_ids: torch.Tensor  # (B, S)
    src_mask: torch.Tensor  # (B, S)
    type_ids: torch.Tensor  # (B,) gold diagram type
    ent_counts: list[int]  # entities per example; global entity index = offset + local
    ent_kind: torch.Tensor  # (E,)
    ent_attrs: dict[str, torch.Tensor]  # (E,) each
    ent_has_label: torch.Tensor  # (E,) bool
    rel_batch: torch.Tensor  # (R,) example of each relation
    rel_src: torch.Tensor  # (R,) local entity index
    rel_tgt: torch.Tensor  # (R,)
    rel_kind: torch.Tensor  # (R,)
    rel_attrs: dict[str, torch.Tensor]  # (R,) each
    rel_has_label: torch.Tensor  # (R,) bool
    graph_attrs: dict[str, torch.Tensor]  # (B,) each
    ent_text: TextBatch
    rel_text: TextBatch
    graph_text: TextBatch
    diagram_type: list[str] = field(default_factory=list)
    memory: Optional[torch.Tensor] = None  # (B, S, H) cached encoder states
    ent_label_emb: Optional[torch.Tensor] = None  # (E, H) frozen-encoder embedding of each gold label
    rel_label_emb: Optional[torch.Tensor] = None  # (R, H) same, for relation labels (zero when unlabeled)

    def to(self, device, non_blocking: bool = False) -> "GraphBatch":
        def mv(v):
            if torch.is_tensor(v):
                return v.to(device, non_blocking=non_blocking)
            if isinstance(v, dict):
                return {k: mv(x) for k, x in v.items()}
            if isinstance(v, TextBatch):
                return TextBatch(**{f.name: mv(getattr(v, f.name)) for f in fields(v)})
            return v

        return GraphBatch(**{f.name: mv(getattr(self, f.name)) for f in fields(self)})

    def __len__(self) -> int:
        return self.src_ids.shape[0]


class GraphCollator:
    """``label_table``/``label_index``: gold label embeddings (see training/label_cache.py); optional."""

    def __init__(self, specials: SpecialTokens, label_table: Optional[torch.Tensor] = None,
                 label_index: Optional[dict[str, int]] = None):
        self.s = specials
        self.label_table, self.label_index = label_table, label_index or {}
        self._warned = False

    def __call__(self, items: list[dict]) -> GraphBatch:
        src_ids, src_mask, memory = pad_sources(items, self.s.pad_id)
        tg: list[GraphTarget] = [it["target"] for it in items]
        counts = [t.n_entities for t in tg]
        offsets = [sum(counts[:b]) for b in range(len(tg))]
        rel_offsets = [sum(len(x.rel_kind) for x in tg[:b]) for b in range(len(tg))]

        def cat(get) -> torch.Tensor:
            return torch.tensor([v for t in tg for v in get(t)], dtype=torch.long)

        labels = [lbl for t in tg for lbl in t.labels]
        label_emb = rel_label_emb = None
        if self.label_table is not None:
            missing = 0

            def lookup(strings: list[str]) -> torch.Tensor:
                nonlocal missing
                out = torch.zeros((len(strings), self.label_table.shape[1]), dtype=self.label_table.dtype)
                for k, lbl in enumerate(strings):
                    if lbl:
                        i = self.label_index.get(lbl)
                        if i is None:  # not in the cache: a zero vector makes its cosine cost and loss constant
                            missing += 1
                        else:
                            out[k] = self.label_table[i]
                return out

            label_emb = lookup(labels)
            rel_strings = [lbl for t in tg for lbl in (t.rel_labels or [""] * len(t.rel_kind))]
            rel_label_emb = lookup(rel_strings)
            if missing and not self._warned:
                log.warning("%d gold label(s) in a batch have no cached embedding; their label-cosine terms "
                            "are skipped (build the label cache from every split you train or validate on)",
                            missing)
                self._warned = True

        ent_rows = [(offsets[b] + i, f, toks) for b, t in enumerate(tg) for i, f, toks in t.ent_text]
        rel_rows = [(rel_offsets[b] + k, f, toks) for b, t in enumerate(tg) for k, f, toks in t.rel_text]
        graph_rows = [(b, f, toks) for b, t in enumerate(tg) for f, toks in t.graph_text]
        rel_has_label = torch.zeros(sum(len(t.rel_kind) for t in tg), dtype=torch.bool)
        rel_has_label[[r for r, _, _ in rel_rows]] = True
        pad, eos = self.s.pad_id, self.s.eos_id
        names_e, names_r, names_g = tg[0].ent_attrs, tg[0].rel_attrs, tg[0].graph_attrs
        return GraphBatch(
            src_ids=src_ids, src_mask=src_mask, memory=memory,
            type_ids=torch.tensor([t.type_id for t in tg], dtype=torch.long),
            diagram_type=[it["diagram_type"] for it in items],
            ent_counts=counts,
            ent_kind=cat(lambda t: t.kind),
            ent_attrs={n: cat(lambda t, n=n: t.ent_attrs[n]) for n in names_e},
            ent_has_label=torch.tensor([bool(x) for x in labels], dtype=torch.bool),
            ent_label_emb=label_emb,
            rel_label_emb=rel_label_emb,
            rel_batch=torch.tensor([b for b, t in enumerate(tg) for _ in t.rel_kind], dtype=torch.long),
            rel_src=cat(lambda t: t.rel_src), rel_tgt=cat(lambda t: t.rel_tgt), rel_kind=cat(lambda t: t.rel_kind),
            rel_attrs={n: cat(lambda t, n=n: t.rel_attrs[n]) for n in names_r},
            rel_has_label=rel_has_label,
            graph_attrs={n: torch.tensor([t.graph_attrs[n] for t in tg], dtype=torch.long) for n in names_g},
            ent_text=_text_batch(ent_rows, pad, eos),
            rel_text=_text_batch(rel_rows, pad, eos),
            graph_text=_text_batch(graph_rows, pad, eos),
        )
