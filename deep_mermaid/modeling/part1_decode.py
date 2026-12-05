"""Part 1 outputs -> typed graphs (docs/plans/structured/005-part1-predictor.md, "Decoding").

1. keep slots with p_exist > threshold
2. kind and categorical attrs: argmax inside the type mask
3. relations: argmax of the pair head over every ordered pair of kept slots (none = no relation);
   or, with ``link_threshold``, a relation when P(any relation) is above it
4. text: greedy label decoder for each kept entity / relation whose has-label head says yes, and for
   every free-text attr the kind carries
5. canonical order
6. optionally (``merge_duplicates``), entities with the same kind and label merged into one

Nothing else is repaired: an invalid graph (say, a message with two senders) goes to the renderer as is.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Optional

import torch

from deep_mermaid.data.collate import pad_sources
from deep_mermaid.graph.caps import FREE_TEXT_CAP, LABEL_CAP
from deep_mermaid.graph.canonical import canonicalize
from deep_mermaid.graph.head_vocab import LABEL, NONE, REL_LABEL
from deep_mermaid.graph.schema import Entity, Graph, Relation, normalize_label


@dataclass
class SourceBatch:
    """Just the description: enough for prediction (no targets needed)."""

    src_ids: torch.Tensor
    src_mask: torch.Tensor
    memory: Optional[torch.Tensor] = None

    def to(self, device) -> "SourceBatch":
        return SourceBatch(self.src_ids.to(device), self.src_mask.to(device),
                           None if self.memory is None else self.memory.to(device))


def source_batch(items: list[dict], pad_id: int) -> SourceBatch:
    return SourceBatch(*pad_sources(items, pad_id))


@dataclass
class Prediction:
    graph: Graph
    exist_probs: list[float] = field(default_factory=list)  # of the kept slots, in slot order


@dataclass
class _Text:
    """One piece of text to write: where it goes and what to start the decoder from."""

    ex: int
    prefix: torch.Tensor  # (D,)
    field: int
    max_len: int
    put: tuple  # ("entity", i, attr) | ("relation", k) | ("graph", attr)


TEXT_CHUNK = 256  # texts decoded together; bounds the per-step memory copy and decoder activations


@torch.no_grad()
def greedy_text(model, texts: list[_Text], memory: torch.Tensor, memory_mask: torch.Tensor,
                eos_id: int, pad_id: int, chunk: int = TEXT_CHUNK) -> list[list[int]]:
    """Greedy decoding, ``chunk`` texts at a time (no KV cache: labels are at most 65 tokens).

    Texts are sorted by their length cap first, so short labels don't run 64 steps
    because a free-text field shares their chunk."""
    order = sorted(range(len(texts)), key=lambda i: texts[i].max_len)
    out: list[list[int]] = [[] for _ in texts]
    for start in range(0, len(order), chunk):
        idx = order[start:start + chunk]
        for i, ids in zip(idx, _greedy_chunk(model, [texts[i] for i in idx], memory, memory_mask, eos_id, pad_id)):
            out[i] = ids
    return out


def _greedy_chunk(model, texts: list[_Text], memory: torch.Tensor, memory_mask: torch.Tensor,
                  eos_id: int, pad_id: int) -> list[list[int]]:
    dec = model.label_decoder
    dev = memory.device
    ex = torch.tensor([t.ex for t in texts], device=dev)
    prefix = torch.stack([t.prefix for t in texts])
    fld = torch.tensor([t.field for t in texts], device=dev)
    limit = torch.tensor([t.max_len for t in texts], device=dev)
    mem, mask = memory[ex], memory_mask[ex]
    M = len(texts)
    seq = torch.full((M, 1), pad_id, dtype=torch.long, device=dev)  # position 0 is the prefix
    done = torch.zeros(M, dtype=torch.bool, device=dev)
    for step in range(int(limit.max()) + 1):
        hidden = dec(prefix, fld, seq, mem, mask)[:, -1]
        nxt = dec.logits(hidden).float().argmax(-1)
        nxt = torch.where(step >= limit, torch.full_like(nxt, eos_id), nxt)  # cap reached: stop
        nxt = torch.where(done, torch.full_like(nxt, pad_id), nxt)
        seq = torch.cat([seq, nxt[:, None]], dim=1)
        done |= nxt == eos_id
        if bool(done.all()):
            break
    out = []
    for row in seq[:, 1:].tolist():
        out.append(row[: row.index(eos_id)] if eos_id in row else row)
    return out


@torch.no_grad()
def predict(model, batch, tokenizer, eos_id: int, pad_id: int, threshold: float = 0.5,
            type_ids: Optional[torch.Tensor] = None, link_threshold: Optional[float] = None,
            merge_duplicates: bool = False, link_floor: Optional[float] = None) -> list[Prediction]:
    """Predicted graphs for ``batch`` (a SourceBatch or GraphBatch). ``type_ids``: condition on these
    types instead of the type head's prediction (e.g. the gold type, to isolate structure errors).

    ``link_threshold``: a pair is a relation when P(any relation) = 1 - P(none) is above it, and its
    kind is the most likely relation kind (None: plain argmax, where a relation whose probability is
    split over several kinds loses to none). ``merge_duplicates``: merge entities with the same kind
    and label (see ``merge_duplicate_entities``). ``link_floor``: an entity left with no relation gets
    its most likely one if P(any relation) is above this (see ``_add_floor_links``)."""
    was = model.training
    model.eval()
    try:
        out = model(batch, type_ids=type_ids)
        return _decode(model, out, tokenizer, eos_id, pad_id, threshold, link_threshold, merge_duplicates,
                       link_floor)
    finally:
        model.train(was)


# Kinds whose entities legitimately repeat with the same label (two messages "OK"): never merged.
REPEATABLE_KINDS = frozenset({"message"})


def merge_duplicate_entities(g: Graph, probs: Optional[list[float]] = None) -> tuple[Graph, list[float]]:
    """Merge entities with the same kind and label into the first of them; relations follow.

    Part 1's slots can collapse onto one entity and decode the same label several times. Unlabeled
    entities and ``REPEATABLE_KINDS`` are kept as they are. Relations that become identical are kept
    once, and self-loops that only exist because two duplicates were merged are dropped. ``probs``
    (one per entity, in entity order, e.g. exist probabilities) is filtered the same way. Entity
    order is kept (the first of each group stays where it was); the caller canonicalizes.
    """
    first: dict[tuple, int] = {}
    remap, ents, keep_p = {}, [], []
    for i, e in enumerate(g.entities):
        key = (e.kind, normalize_label(e.label))
        if e.label and e.kind not in REPEATABLE_KINDS and key in first:
            remap[i] = first[key]
            continue
        if e.label and e.kind not in REPEATABLE_KINDS:
            first[key] = len(ents)
        remap[i] = len(ents)
        ents.append(e)
        if probs is not None:
            keep_p.append(probs[i])
    seen, rels = set(), []
    for r in g.relations:
        src, tgt = remap[r.src], remap[r.tgt]
        if src == tgt and r.src != r.tgt:
            continue
        key = (r.kind, src, tgt, r.label, json.dumps(r.attrs, sort_keys=True))
        if key in seen:
            continue
        seen.add(key)
        rels.append(Relation(src, tgt, r.kind, r.label, dict(r.attrs)))
    return Graph(g.diagram_type, dict(g.attrs), ents, rels), keep_p


def _add_floor_links(kind_ids: torch.Tensor, p_link: torch.Tensor, best_kind: torch.Tensor, n: int,
                     floor: float) -> torch.Tensor:
    """Give each entity left without any relation its single most likely one (in or out, not a
    self-loop) when that pair's P(any relation) is above ``floor``. Keeps a cautious relation head
    from leaving entities, or whole graphs, unconnected. (n*n,) pair order: src * n + tgt."""
    kind_ids = kind_ids.clone()
    pl = p_link.view(n, n).clone()
    pl.fill_diagonal_(-1.0)
    for i in range(n):
        linked = kind_ids.view(n, n)
        if bool(linked[i].any()) or bool(linked[:, i].any()):
            continue
        out_j, in_j = int(pl[i].argmax()), int(pl[:, i].argmax())
        p = (i * n + out_j) if pl[i, out_j] >= pl[in_j, i] else (in_j * n + i)
        if float(p_link[p]) > floor:
            kind_ids[p] = best_kind[p]
    return kind_ids


@torch.no_grad()
def predict_dataset(model, dataset, tokenizer, *, threshold: float = 0.5, gold_type: bool = False,
                    batch_size: int = 32, device=None, limit: Optional[int] = None,
                    log_every: Optional[int] = None, link_threshold: Optional[float] = None,
                    merge_duplicates: bool = False, link_floor: Optional[float] = None) -> list[Prediction]:
    """Predicted graph for every row of ``dataset`` (a MermaidDataset), in dataset order (plan 007, step 1).

    ``gold_type``: condition on each row's gold diagram type instead of the type head's prediction.
    ``link_threshold`` / ``merge_duplicates`` / ``link_floor``: passed to ``predict``.
    """
    import logging

    device = device or next(model.parameters()).device
    sp, hv = dataset.specials, model.hv
    n = len(dataset) if limit is None else min(limit, len(dataset))
    preds: list[Prediction] = []
    for k, start in enumerate(range(0, n, batch_size)):
        idx = list(range(start, min(start + batch_size, n)))
        batch = source_batch([dataset[i] for i in idx], sp.pad_id).to(device)
        type_ids = None
        if gold_type:
            unknown = {dataset.examples[i]["diagram_type"] for i in idx} - set(hv.types)
            if unknown:
                raise ValueError(f"gold type {sorted(unknown)} not in the checkpoint's vocab {hv.types}")
            type_ids = torch.tensor([hv.type_id(dataset.examples[i]["diagram_type"]) for i in idx], device=device)
        preds += predict(model, batch, tokenizer, sp.eos_id, sp.pad_id, threshold, type_ids,
                         link_threshold=link_threshold, merge_duplicates=merge_duplicates, link_floor=link_floor)
        if log_every and (k + 1) % log_every == 0:
            logging.getLogger(__name__).info("predicted %d / %d graphs", len(preds), n)
    return preds


def _value(head, logits: torch.Tensor):
    return head.values[int(logits.argmax())]


def _decode(model, out, tokenizer, eos_id: int, pad_id: int, threshold: float,
            link_threshold: Optional[float] = None, merge_duplicates: bool = False,
            link_floor: Optional[float] = None) -> list[Prediction]:
    hv = model.hv
    so = out.final
    B = so.exist.shape[0]
    probs = torch.sigmoid(so.exist)
    graphs, texts, keep_probs = [], [], []
    for b in range(B):
        t = hv.types[int(out.type_ids[b])]
        kept = (probs[b] > threshold).nonzero().squeeze(-1)
        keep_probs.append([float(probs[b, s]) for s in kept])
        kinds = [hv.entity_kind.values[int(k)] for k in so.kind[b, kept].argmax(-1)]
        kind_attrs = hv.entity_kind_attrs.get(t, {})
        ents = []
        for i, (s, kind) in enumerate(zip(kept.tolist(), kinds)):
            attrs = {}
            for name in kind_attrs.get(kind, []):
                if name in hv.entity_attrs:
                    attrs[name] = _value(hv.entity_attrs[name], so.ent_attrs[name][b, s])
                else:  # free text
                    attrs[name] = ""
                    texts.append(_Text(b, so.q[b, s], hv.field_id(name), FREE_TEXT_CAP, ("entity", i, name)))
            if so.has_label[b, s] > 0:
                texts.append(_Text(b, so.q[b, s], hv.field_id(LABEL), LABEL_CAP, ("entity", i, None)))
            ents.append(Entity(kind, "", attrs))

        rels = []
        n = len(kept)
        if n and model.cfg.predict_relations:
            si, sj = kept.repeat_interleave(n), kept.repeat(n)
            pv = model.pair_vectors(so.q[b, si], so.q[b, sj])
            tid = out.type_ids[b].repeat(n * n)
            rel_logits = model.rel_kind_logits(pv, tid)
            p_link = 1 - rel_logits.float().softmax(-1)[:, 0]
            best_kind = rel_logits[:, 1:].argmax(-1) + 1
            if link_threshold is None:
                kind_ids = rel_logits.argmax(-1)
            else:  # relation or not on P(any relation), then the most likely relation kind
                kind_ids = torch.where(p_link > link_threshold, best_kind, torch.zeros_like(best_kind))
            if link_floor is not None and n > 1:
                kind_ids = _add_floor_links(kind_ids, p_link, best_kind, n, link_floor)
            attr_logits = model.rel_attr_logits(pv, tid)
            has_lbl = model.rel_has_label_logits(pv) > 0
            rel_kind_attrs = hv.relation_kind_attrs.get(t, {})
            for p in (kind_ids != 0).nonzero().squeeze(-1).tolist():
                kind = hv.relation_kind.values[int(kind_ids[p])]
                assert kind != NONE
                attrs = {name: _value(hv.relation_attrs[name], attr_logits[name][p])
                         for name in rel_kind_attrs.get(kind, []) if name in hv.relation_attrs}
                if has_lbl[p]:
                    texts.append(_Text(b, pv[p], hv.field_id(REL_LABEL), LABEL_CAP, ("relation", len(rels))))
                rels.append(Relation(p // n, p % n, kind, "", attrs))

        gattrs = {}
        for name in hv.raw["types"].get(t, {}).get("graph_attrs", {}):
            gattrs[name] = _value(hv.graph_attrs[name], so.graph_attrs[name][b])
        for name in hv.graph_text_fields(t):
            gattrs[name] = ""
            texts.append(_Text(b, so.graph_vec[b], hv.field_id(name), FREE_TEXT_CAP, ("graph", name)))
        graphs.append(Graph(t, gattrs, ents, rels))

    for tx, ids in zip(texts, greedy_text(model, texts, out.memory, out.memory_mask, eos_id, pad_id)):
        s = tokenizer.decode(ids, skip_special_tokens=True)
        g = graphs[tx.ex]
        if tx.put[0] == "entity":
            _, i, name = tx.put
            if name is None:
                g.entities[i].label = s
            else:
                g.entities[i].attrs[name] = s
        elif tx.put[0] == "relation":
            g.relations[tx.put[1]].label = s
        else:
            g.attrs[tx.put[1]] = s
    if merge_duplicates and graphs:  # before canonical order, while entity i is still kept slot i
        graphs, keep_probs = map(list, zip(*(merge_duplicate_entities(g, p) for g, p in zip(graphs, keep_probs))))
    return [Prediction(canonicalize(g), p) for g, p in zip(graphs, keep_probs)]
