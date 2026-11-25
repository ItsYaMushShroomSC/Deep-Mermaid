"""Canonical entity order and ID renaming (plan 002, decisions 9, 10 and 12).

One order is used everywhere: the renderer's input, ``n0, n1, ...`` in renamed
code, and the renaming of every model's outputs before BLEU/chrF. It is computed
from the graph alone, so predicted graphs (which have no "order of appearance")
get one too.
"""

from __future__ import annotations

import json
import re
from collections import deque
from dataclasses import dataclass, field

from deep_mermaid.data.diagram_types import infer_diagram_type
from deep_mermaid.eval.mermaid_validity import DEFAULT_VALIDATOR_DIR
from deep_mermaid.graph.schema import Entity, Graph, Relation, graphs_equal, normalize_label


def canonical_order(g: Graph) -> list[int]:
    """Return old entity indices in canonical order.

    BFS from the roots (no incoming relation, self-loops ignored). Roots and
    siblings are ordered by (label, kind, attrs, outgoing-relation signature),
    then by original index. When the queue empties (cycles, unreached parts),
    BFS restarts from the smallest unvisited entity.
    """
    n = len(g.entities)
    out: list[list[Relation]] = [[] for _ in range(n)]
    indeg = [0] * n
    for r in g.relations:
        out[r.src].append(r)
        if r.src != r.tgt:
            indeg[r.tgt] += 1
    sig = [tuple(sorted((r.kind, normalize_label(g.entities[r.tgt].label)) for r in out[i])) for i in range(n)]

    def key(i: int) -> tuple:
        e = g.entities[i]
        return (normalize_label(e.label), e.kind, json.dumps(e.attrs, sort_keys=True), sig[i], i)

    seen = [False] * n
    order: list[int] = []
    queue: deque[int] = deque()
    for i in sorted((i for i in range(n) if indeg[i] == 0), key=key):
        seen[i] = True
        queue.append(i)
    while len(order) < n:
        if not queue:
            i = min((i for i in range(n) if not seen[i]), key=key)
            seen[i] = True
            queue.append(i)
        i = queue.popleft()
        order.append(i)
        for r in sorted(out[i], key=lambda r: (r.kind, key(r.tgt))):
            if not seen[r.tgt]:
                seen[r.tgt] = True
                queue.append(r.tgt)
    return order


def canonicalize(g: Graph) -> Graph:
    """Reorder entities canonically and sort relations by (src, tgt)."""
    order = canonical_order(g)
    pos = {old: new for new, old in enumerate(order)}
    entities = [Entity(e.kind, e.label, dict(e.attrs), e.id) for e in (g.entities[i] for i in order)]
    relations = sorted((Relation(pos[r.src], pos[r.tgt], r.kind, r.label, dict(r.attrs)) for r in g.relations),
                       key=lambda r: (r.src, r.tgt, r.kind))
    return Graph(g.diagram_type, dict(g.attrs), entities, relations)


# --- ID renaming ----------------------------------------------------------------

@dataclass
class RenameResult:
    code: str  # renamed and cleaned code; the original code when ok is False
    ok: bool
    error: str | None = None
    removed: dict[str, int] = field(default_factory=dict)  # styling/notes removed (decision 12)


class RenameError(Exception):
    pass


def _quote(label: str) -> str:
    return label.replace('"', "#quot;")


def _new_ids(g: Graph) -> dict[int, str]:
    order = canonical_order(g)
    return {old: f"n{new}" for new, old in enumerate(order)}


def _plan_flowchart(code: str, raw: dict, tokens: list, g: Graph) -> list[tuple[int, int, str]]:
    ids = _new_ids(g)
    new_id = {e.id: ids[i] for i, e in enumerate(g.entities)}
    bare = {v["id"] for v in raw["vertices"] if v["type"] is None and v["text"] == v["id"]}
    needs_label = {e.id: e.label for e in g.entities
                   if (e.kind == "node" and e.id in bare) or (e.kind == "subgraph" and e.label == e.id)}
    subgraph_ids = {e.id for e in g.entities if e.kind == "subgraph"}
    title = {s["id"]: s["title"] for s in raw["subgraphs"]}

    # Mermaid lists subgraphs in closing order; match each header token to its subgraph.
    stack: list[int] = []
    closing: list[int] = []
    for k, t in enumerate(tokens):
        if t[0] == "subgraph":
            stack.append(k)
        elif t[0] == "end" and stack:
            closing.append(stack.pop())
    if stack or len(closing) != len(raw["subgraphs"]):
        raise RenameError("subgraph headers don't match the parsed subgraphs")
    header_of = {k: s["id"] for k, s in zip(closing, raw["subgraphs"])}

    edits: list[tuple[int, int, str]] = []
    labeled: set[str] = set()
    prev = None
    k = 0
    while k < len(tokens):
        name, text, off = tokens[k]
        if name == "subgraph":
            sid = header_of[k]
            j = k + 1
            while j < len(tokens) and tokens[j][0] == "SPACE":
                j += 1
            if j < len(tokens) and tokens[j][0] == "NODE_STRING" and tokens[j][1] == sid:
                repl = new_id[sid] + (f'["{_quote(needs_label[sid])}"]' if sid in needs_label else "")
                edits.append((tokens[j][2], tokens[j][2] + len(sid), repl))
                labeled.add(sid)
                prev, k = "NODE_STRING", j + 1
                continue
            # automatic ID (quoted or multi-word title): rewrite the rest of the header line
            end = j
            while end < len(tokens) and tokens[end][0] not in ("NEWLINE", "SEMI", "end"):
                end += 1
            end_off = tokens[end][2] if end < len(tokens) else len(code)
            edits.append((off + len(text), end_off, f' {new_id[sid]}["{_quote(title[sid])}"]'))
            prev, k = "subgraph_header", end
            continue
        if name == "NODE_STRING" and text in new_id and prev not in ("GRAPH", "DIR", "direction"):
            repl = new_id[text]
            if text in needs_label and text not in labeled and text not in subgraph_ids:
                repl += f'["{_quote(needs_label[text])}"]'
                labeled.add(text)
            edits.append((off, off + len(text), repl))
        if name != "SPACE":
            prev = name
        k += 1
    return edits


def _locate(code: str, text: str, off: int) -> int:
    """Position of ``text`` as a whole word at or after ``off`` on the same line.

    Some lexer rules match more than the ID (``state ch <<choice>>`` gives the
    token ``ch`` positioned at ``state``), so the ID is searched from there.
    """
    m = re.compile(r"(?<![\w.-])" + re.escape(text) + r"(?![\w.-])").search(code, off)
    if not m or "\n" in code[off:m.start()]:
        raise RenameError(f"can't locate {text!r} at offset {off}")
    return m.start()


_STATE_ID_TOKENS = {"ID", "CHOICE", "FORK", "JOIN", "COMPOSIT_STATE"}


def _plan_state(code: str, raw: dict, tokens: list, g: Graph) -> list[tuple[int, int, str]]:
    ids = _new_ids(g)
    hidden = {e.id: ids[i] for i, e in enumerate(g.entities)
              if e.kind in ("state", "composite") and e.label != e.id}
    edits = []
    for name, text, off in tokens:
        if name in _STATE_ID_TOKENS and text.strip() in hidden:
            sid = text.strip()
            start = _locate(code, sid, off)
            edits.append((start, start + len(sid), hidden[sid]))
    return edits


def _plan_mindmap(code: str, raw: dict, tokens: list, g: Graph) -> list[tuple[int, int, str]]:
    ids = _new_ids(g)
    # Each node starts with NODE_ID, or with NODE_DSTART when it has no ID (`["text"]`).
    starts = [t for k, t in enumerate(tokens)
              if t[0] == "NODE_ID" or (t[0] == "NODE_DSTART" and (k == 0 or tokens[k - 1][0] != "NODE_ID"))]
    if len(starts) != len(g.entities):
        raise RenameError(f"{len(starts)} node tokens for {len(g.entities)} nodes")
    edits = []
    for i, ((name, text, off), e) in enumerate(zip(starts, g.entities)):
        if name == "NODE_DSTART":  # no ID: insert one before the bracket
            edits.append((off, off, ids[i]))
            continue
        if text.strip() != (e.id or "").strip():
            raise RenameError(f"node token {text!r} doesn't match node {e.id!r}")
        # A default-shape node shows its ID as its text, and has no other syntax: keep it.
        if e.attrs.get("shape") != "default":
            start = off + len(text) - len(text.lstrip())
            edits.append((start, start + len(text.strip()), ids[i]))
    return edits


def _plan_sequence(code: str, raw: dict, tokens: list, g: Graph) -> list[tuple[int, int, str]]:
    """Aliased participants (`participant A as Alice`): the ID is hidden, so rename it."""
    ids = _new_ids(g)
    hidden = {e.id: ids[i] for i, e in enumerate(g.entities)
              if e.kind in ("participant", "actor") and e.label != e.id}
    edits = []
    for name, text, off in tokens:
        if name == "ACTOR" and text.strip() in hidden:
            pid = text.strip()
            start = off + len(text) - len(text.lstrip())  # exact for this lexer; IDs touch arrows (`A->>B`)
            if not code.startswith(pid, start):
                start = _locate(code, pid, off)
            edits.append((start, start + len(pid), hidden[pid]))
    return edits


_GANTT_TAG_WORDS = {"done", "active", "crit", "milestone", "vert"}


def _plan_gantt(code: str, raw: dict, tokens: list, g: Graph) -> list[tuple[int, int, str]]:
    """Task IDs are hidden: rename them in each task's data, in the ID slot and in `after` lists."""
    ids = _new_ids(g)
    new_id = {e.id: ids[i] for i, e in enumerate(g.entities) if e.kind == "task" and e.id}
    edits = []
    for name, text, off in tokens:
        if name != "taskData" or not new_id:
            continue
        if code[off:off + len(text)] != text:
            raise RenameError(f"task data not found at offset {off}")
        pieces = text.split(",")
        k = 0
        while k < len(pieces) and pieces[k].strip().lstrip(":").strip() in _GANTT_TAG_WORDS:
            k += 1
        rest = len(pieces) - k

        def rename(piece: str, words: bool) -> str:
            if words:  # `after a b`
                return re.sub(r"(?<![\w.-])([\w.-]+)(?![\w.-])",
                              lambda m: new_id.get(m.group(1), m.group(1)) if m.group(1) != "after" else "after",
                              piece)
            stripped = piece.strip().lstrip(":").strip()
            return piece.replace(stripped, new_id[stripped], 1) if stripped in new_id else piece

        if rest >= 3:  # id, start, end
            pieces[k] = rename(pieces[k], words=False)
            k += 1
        if rest >= 2 and pieces[k].strip().lstrip(":").strip().startswith("after"):
            pieces[k] = rename(pieces[k], words=True)
        new_text = ",".join(pieces)
        if new_text != text:
            edits.append((off, off + len(text), new_text))
    return edits


def _plan_nothing(code: str, raw: dict, tokens: list, g: Graph) -> list[tuple[int, int, str]]:
    return []  # class names and ER entity names are the visible labels


_PLANNERS = {"flowchart": _plan_flowchart, "stateDiagram": _plan_state, "mindmap": _plan_mindmap,
             "sequenceDiagram": _plan_sequence, "classDiagram": _plan_nothing, "erDiagram": _plan_nothing,
             "gantt": _plan_gantt}
_RENAMED = re.compile(r"n\d+")


def _apply(code: str, edits: list[tuple[int, int, str]]) -> str:
    last = len(code) + 1
    for start, end, repl in sorted(edits, reverse=True):
        if end > last:
            raise RenameError("overlapping edits")
        code = code[:start] + repl + code[end:]
        last = start
    return code


def canonicalize_ids(codes: list[str], validator_dir=DEFAULT_VALIDATOR_DIR, timeout_s: float = 600,
                     originals: list | None = None) -> list[RenameResult]:
    """Remove styling/notes/comments and rename IDs to ``n{canonical index}``.

    Every result is verified: the new code must extract to a graph equal to the
    original's, with each renamed ID at its canonical position. Otherwise the
    original code is returned with ``ok=False``. Pass ``originals`` (the
    ExtractResults of ``codes``, in order) to skip extracting them again.
    """
    from deep_mermaid.graph.extract import (
        FROM_RAW, SUPPORTED_TYPES, extract_graphs, run_extractor, strip_styling,
    )

    results: list[RenameResult | None] = [None] * len(codes)
    todo: list[int] = []
    cleaned: list[str] = []
    removed: list[dict] = []
    for i, code in enumerate(codes):
        t = infer_diagram_type(code)
        if t not in SUPPORTED_TYPES:
            results[i] = RenameResult(code, False, f"unsupported:{t}")
            continue
        c, r = strip_styling(code, t)
        r.pop("markdown_label", None)
        todo.append(i)
        cleaned.append(c)
        removed.append(r)

    lexed = run_extractor(cleaned, tokens=True, validator_dir=validator_dir, timeout_s=timeout_s)
    if originals is None:
        originals = extract_graphs([codes[i] for i in todo], validator_dir=validator_dir, timeout_s=timeout_s)
    else:
        if len(originals) != len(codes):
            raise ValueError(f"{len(originals)} originals for {len(codes)} codes")
        originals = [originals[i] for i in todo]
    candidates: dict[int, str] = {}
    for j, (i, out) in enumerate(zip(todo, lexed)):
        if out.get("raw") is None or out.get("tokens") is None:
            results[i] = RenameResult(codes[i], False, out.get("error") or "no tokens", removed[j])
            continue
        try:
            g, _ = FROM_RAW[out["type"]](out["raw"])
            edits = _PLANNERS[out["type"]](cleaned[j], out["raw"], out["tokens"], g)
            candidates[j] = _apply(cleaned[j], edits)
        except (RenameError, KeyError) as e:
            results[i] = RenameResult(codes[i], False, f"{type(e).__name__}: {e}", removed[j])

    keys = list(candidates)
    rechecked = extract_graphs([candidates[j] for j in keys], validator_dir=validator_dir, timeout_s=timeout_s)
    for j, new in zip(keys, rechecked):
        i, orig = todo[j], originals[j]
        if orig.graph is None:
            results[i] = RenameResult(codes[i], False, f"original: {orig.error}", removed[j])
            continue
        if new.graph is None:
            results[i] = RenameResult(codes[i], False, f"renamed code doesn't parse: {new.error}", removed[j])
            continue
        ok, diff = graphs_equal(orig.graph, new.graph)
        if ok:
            for k, e in enumerate(canonicalize(new.graph).entities):
                if e.id and _RENAMED.fullmatch(e.id) and e.id != f"n{k}":
                    ok, diff = False, f"entity {k} has id {e.id}"
                    break
        results[i] = RenameResult(candidates[j] if ok else codes[i], ok, diff, removed[j])
    return results  # type: ignore[return-value]
