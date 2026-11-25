"""Mermaid code -> Graph, using Mermaid's own parser (tools/mermaid_validator/extract.mjs).

The Node script dumps the parsed diagram as plain JSON. Everything that maps
Mermaid's internal names to our vocabulary lives here, one ``from_raw_<type>``
per diagram type, so the tables can be tested without Node.
"""

from __future__ import annotations

import json
import os
import re
import subprocess
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field

from deep_mermaid.eval.mermaid_validity import DEFAULT_VALIDATOR_DIR, ValidatorError, check_validator
from deep_mermaid.graph.schema import Entity, Graph, Relation

SUPPORTED_TYPES = ("flowchart", "stateDiagram", "mindmap")


@dataclass
class ExtractResult:
    graph: Graph | None  # None if the code doesn't parse or its type is unsupported
    error: str | None = None
    dropped: dict[str, int] = field(default_factory=dict)  # features the graph can't express
    tokens: list | None = None  # [[name, text, offset], ...] when requested
    raw: dict | None = None  # the Node script's dump, when requested


# --- labels -----------------------------------------------------------------

# Mermaid swaps entity codes for placeholders before parsing (#quot; -> ﬂ°quot¶ß,
# #35; -> ﬂ°°35¶ß) and its sanitizer turns & < > into HTML entities.
_ENT_NUM = re.compile("ﬂ°°(\\d+)¶ß")
_ENT_NAME = re.compile("ﬂ°(\\w+)¶ß")


def decode_label(s: str | None) -> str:
    s = _ENT_NUM.sub(r"#\1;", s or "")
    s = _ENT_NAME.sub(r"#\1;", s)
    return s.replace("&lt;", "<").replace("&gt;", ">").replace("&amp;", "&")


# --- styling and notes (decision 12): counted, and removed by strip_styling ---

_RULES: dict[str, list[tuple[str, re.Pattern]]] = {
    "flowchart": [
        ("classDef", re.compile(r"^\s*classDef\s.*$")),
        ("class", re.compile(r"^\s*class\s+[\w,\s-]+\s+[\w-]+\s*;?\s*$")),
        ("style", re.compile(r"^\s*style\s+\S+\s+[\w-]+\s*:.*$")),
        ("linkStyle", re.compile(r"^\s*linkStyle\s.*$")),
        ("click", re.compile(r"^\s*click\s+\S+.*$")),
    ],
    "stateDiagram": [
        ("classDef", re.compile(r"^\s*classDef\s.*$")),
        ("class", re.compile(r"^\s*class\s+[\w,\s-]+\s+[\w-]+\s*;?\s*$")),
        ("style", re.compile(r"^\s*style\s+\S+\s+[\w-]+\s*:.*$")),
        ("note", re.compile(r"^\s*note\s+(left|right)\s+of\s+[^:\n]+:.*$")),
    ],
    "mindmap": [
        ("icon", re.compile(r"^\s*::icon\(.*\)\s*$")),
        ("class", re.compile(r"^\s*:::.*$")),
    ],
}
_COMMENT = re.compile(r"^\s*%%.*$")
_CLASS_SHORTHAND = re.compile(r":::[\w-]+")
_NOTE_START = re.compile(r"^\s*note\s+(left|right)\s+of\s+[^:\n]+$")
_NOTE_END = re.compile(r"^\s*end\s+note\s*$")
_MARKDOWN = re.compile(r"[\"']`")


def strip_styling(code: str, diagram_type: str) -> tuple[str, dict[str, int]]:
    """Remove styling, notes and ``%%`` comments (decision 12).

    Returns the cleaned code and how many of each feature were removed.
    ``markdown_label`` is counted but not removed.
    """
    counts: Counter = Counter()
    rules = _RULES.get(diagram_type, [])
    out: list[str] = []
    in_note = False
    for i, line in enumerate(code.split("\n")):
        if in_note:
            in_note = not _NOTE_END.match(line)
            continue
        if i > 0 and _COMMENT.match(line):  # never the header line
            counts["comment"] += 1
            continue
        if diagram_type == "stateDiagram" and _NOTE_START.match(line):
            counts["note"] += 1
            in_note = True
            continue
        hit = next((name for name, rx in rules if rx.match(line)), None)
        if hit:
            counts[hit] += 1
            continue
        if diagram_type in ("flowchart", "stateDiagram"):
            line, k = _CLASS_SHORTHAND.subn("", line)
            counts["class"] += k
        counts["markdown_label"] += len(_MARKDOWN.findall(line))
        out.append(line)
    return "\n".join(out), {k: v for k, v in counts.items() if v}


# --- flowchart ----------------------------------------------------------------

FLOW_SHAPES = {None: "rect", "square": "rect", "rect": "rect", "odd": "asymmetric", "cyl": "cylinder"}
FLOW_STROKES = {"normal": "solid", "thick": "thick", "dotted": "dotted", "invisible": "invisible"}
FLOW_HEADS = {"arrow_point": "arrow", "arrow_open": "open", "arrow_circle": "circle", "arrow_cross": "cross"}


class _Builder:
    """Collects relations, keeping the first per ordered pair (decision 4)."""

    def __init__(self) -> None:
        self.relations: list[Relation] = []
        self.pairs: set[tuple[int, int]] = set()
        self.dropped: Counter = Counter()

    def add(self, src: int, tgt: int, kind: str, label: str = "", attrs: dict | None = None) -> None:
        if (src, tgt) in self.pairs:
            self.dropped["duplicate_relation"] += 1
            return
        self.pairs.add((src, tgt))
        self.relations.append(Relation(src, tgt, kind, label, attrs or {}))


def from_raw_flowchart(raw: dict) -> tuple[Graph, Counter]:
    b = _Builder()
    sg_ids = {s["id"] for s in raw["subgraphs"]}
    entities: list[Entity] = []
    index: dict[str, int] = {}
    for v in raw["vertices"]:
        if v["id"] in sg_ids:  # a subgraph used as an edge endpoint is also listed as a vertex
            continue
        index[v["id"]] = len(entities)
        shape = FLOW_SHAPES.get(v["type"], v["type"])
        entities.append(Entity("node", decode_label(v["text"]), {"shape": shape}, v["id"]))
    for s in reversed(raw["subgraphs"]):  # Mermaid lists innermost first; declared order is outer first
        index[s["id"]] = len(entities)
        entities.append(Entity("subgraph", decode_label(s["title"]), {}, s["id"]))

    for e in raw["edges"]:
        if e["start"] not in index or e["end"] not in index:
            b.dropped["unknown_endpoint"] += 1
            continue
        t = e["type"] or "arrow_point"
        both = t.startswith("double_")
        head = FLOW_HEADS.get(t.removeprefix("double_"), t)
        kind = FLOW_STROKES.get(e["stroke"], e["stroke"] or "solid")
        if (e.get("length") or 1) > 1:
            b.dropped["edge_length"] += 1
        b.add(index[e["start"]], index[e["end"]], kind, decode_label(e["text"]),
              {"head": head, "both_ends": both})

    parent: dict[str, str] = {}
    for s in raw["subgraphs"]:  # innermost first, so a node's innermost subgraph wins
        for child in s["nodes"]:
            if child not in index or child == s["id"]:
                continue
            if child in parent:
                b.dropped["multi_parent"] += 1
                continue
            parent[child] = s["id"]
            b.add(index[s["id"]], index[child], "contains")

    attrs = {"direction": raw.get("direction") or "TB"}
    return Graph("flowchart", attrs, entities, b.relations), b.dropped


# --- state ----------------------------------------------------------------------

STATE_SHAPES = ("choice", "fork", "join")
_BARE_SHAPE = re.compile(r"<<(choice|fork|join)>>")


def from_raw_state(raw: dict) -> tuple[Graph, Counter]:
    b = _Builder()
    entities: list[Entity] = []
    index: dict[str, int] = {}
    descriptions: dict[int, list[str]] = {}
    direction = raw.get("direction") or "TB"

    def scope_name(parent: int | None) -> str:
        return "root" if parent is None else (entities[parent].id or f"e{parent}")

    def ensure(sid: str, parent: int | None, start: bool | None = None) -> int:
        if sid in index:
            return index[sid]
        kind = "start" if start is True else "end" if start is False else "state"
        index[sid] = len(entities)
        # Start/end IDs inside concurrency regions contain a random divider ID; use the scope's name.
        eid = f"{scope_name(parent)}_{kind}" if kind in ("start", "end") else sid
        entities.append(Entity(kind, "", {} if kind in ("start", "end") else {"shape": "default"}, eid))
        if parent is not None:
            b.add(parent, index[sid], "contains")
        return index[sid]

    def walk(doc: list, parent: int | None) -> None:
        nonlocal direction
        regions = 0
        prev: dict | None = None
        for st in doc:
            if isinstance(st, str):  # `state X` inside a composite comes back as a bare ID
                st = {"stmt": "state", "id": st, "type": "default"}
            kind = st.get("stmt")
            if kind == "state":
                if "note" in st:  # counted by strip_styling
                    continue
                m = _BARE_SHAPE.fullmatch(st.get("id") or "")
                if m:  # `X <<choice>>` without `state`: Mermaid adds a state named "<<choice>>"
                    b.dropped["bare_shape_syntax"] += 1
                    if prev is not None and prev.get("stmt") == "state" and prev.get("id") in index:
                        entities[index[prev["id"]]].attrs["shape"] = m.group(1)
                    continue
                if st.get("type") == "divider":  # concurrency region (`--` inside a composite)
                    regions += 1
                    r = len(entities)
                    entities.append(Entity("region", "", {}, f"{scope_name(parent)}/region{regions}"))
                    if parent is not None:
                        b.add(parent, r, "contains")
                    walk(st.get("doc") or [], r)
                    continue
                prev = st
                i = ensure(st["id"], parent)
                if st.get("type") in STATE_SHAPES:
                    entities[i].attrs["shape"] = st["type"]
                if st.get("description"):
                    descriptions.setdefault(i, []).append(st["description"])
                if st.get("doc") is not None:
                    entities[i].kind = "composite"
                    walk(st["doc"], i)
            elif kind == "relation":
                prev = st
                a = ensure(st["state1"]["id"], parent, st["state1"].get("start"))
                c = ensure(st["state2"]["id"], parent, st["state2"].get("start"))
                b.add(a, c, "transition", decode_label(st.get("description") or ""))
            elif kind == "dir":
                if parent is None:
                    direction = st.get("value") or direction
                else:
                    b.dropped["nested_direction"] += 1
            elif kind not in ("classDef", "applyClass", "style"):  # those are counted by strip_styling
                b.dropped[f"stmt_{kind}"] += 1

    walk((raw.get("root") or {}).get("doc") or [], None)
    for i, e in enumerate(entities):
        if e.kind in ("start", "end", "region"):
            continue
        if i in descriptions:
            e.label = "<br>".join(decode_label(d) for d in descriptions[i])
        elif e.attrs.get("shape") in STATE_SHAPES:
            e.label = ""  # choice/fork/join show no text; their ID is hidden
        else:
            e.label = e.id or ""
    return Graph("stateDiagram", {"direction": direction}, entities, b.relations), b.dropped


# --- mindmap ------------------------------------------------------------------

MINDMAP_SHAPES = {0: "default", 1: "round", 2: "square", 3: "circle", 4: "cloud", 5: "bang", 6: "hexagon"}


def from_raw_mindmap(raw: dict) -> tuple[Graph, Counter]:
    b = _Builder()
    entities: list[Entity] = []

    def visit(node: dict, parent: int | None) -> None:
        i = len(entities)
        shape = MINDMAP_SHAPES.get(node.get("type"), str(node.get("type")))
        entities.append(Entity("node", decode_label(node.get("descr")), {"shape": shape}, node.get("nodeId")))
        if parent is not None:  # icons and classes are counted by strip_styling
            b.add(parent, i, "child")
        for c in node.get("children") or []:
            visit(c, i)

    if raw.get("root"):
        visit(raw["root"], None)
    return Graph("mindmap", {}, entities, b.relations), b.dropped


FROM_RAW = {"flowchart": from_raw_flowchart, "stateDiagram": from_raw_state, "mindmap": from_raw_mindmap}


# --- Node plumbing ------------------------------------------------------------

MIN_PER_WORKER = 250  # below this, a second Node process costs more to start than it saves


def default_workers() -> int:
    return max(1, min(8, (os.cpu_count() or 2) // 2))


def run_extractor(codes: list[str], tokens: bool = False, validator_dir=DEFAULT_VALIDATOR_DIR,
                  timeout_s: float = 600, workers: int | None = None) -> list[dict]:
    """Run extract.mjs on a batch. Returns its raw output dicts, in input order.

    Large batches are split across up to ``workers`` Node processes running in
    parallel (default: half the CPU cores, at most 8).
    """
    if not codes:
        return []
    d = check_validator(validator_dir)
    if not (d / "extract.mjs").is_file():
        raise ValidatorError(f"extractor not found: {d / 'extract.mjs'}")
    n = max(1, min(workers or default_workers(), len(codes) // MIN_PER_WORKER))
    if n == 1:
        return _run_extractor_once(codes, tokens, d, timeout_s)
    size = -(-len(codes) // n)
    chunks = [codes[i:i + size] for i in range(0, len(codes), size)]
    with ThreadPoolExecutor(len(chunks)) as pool:
        parts = list(pool.map(lambda c: _run_extractor_once(c, tokens, d, timeout_s), chunks))
    return [o for part in parts for o in part]


def _run_extractor_once(codes: list[str], tokens: bool, d, timeout_s: float) -> list[dict]:
    stdin = "".join(json.dumps({"id": i, "code": c, "tokens": tokens}) + "\n" for i, c in enumerate(codes))
    try:
        proc = subprocess.run(["node", "extract.mjs"], input=stdin, capture_output=True,
                              text=True, encoding="utf-8", cwd=d, timeout=timeout_s)
    except subprocess.TimeoutExpired as e:
        raise ValidatorError(f"extractor timed out after {timeout_s}s on {len(codes)} diagrams") from e
    if proc.returncode != 0:
        raise ValidatorError(f"extractor exited with {proc.returncode}: {proc.stderr.strip()[-2000:]}")
    lines = [ln for ln in proc.stdout.splitlines() if ln.strip()]
    if len(lines) != len(codes):
        raise ValidatorError(f"extractor returned {len(lines)} results for {len(codes)} inputs")
    outs = [json.loads(ln) for ln in lines]
    for i, o in enumerate(outs):
        if o.get("id") != i:
            raise ValidatorError(f"extractor result {i} has id {o.get('id')!r}")
    return outs


def graph_from_output(out: dict, code: str | None = None, keep_raw: bool = False) -> ExtractResult:
    """Map one extract.mjs output dict to an ExtractResult."""
    if out.get("raw") is None:
        return ExtractResult(None, out.get("error") or "no output")
    try:
        graph, dropped = FROM_RAW[out["type"]](out["raw"])
    except Exception as e:  # an unexpected parser shape fails this diagram, never the batch
        return ExtractResult(None, f"mapping: {type(e).__name__}: {e}")
    if code is not None:
        dropped = dropped + Counter(strip_styling(code, out["type"])[1])
    return ExtractResult(graph, out.get("error"), dict(dropped), out.get("tokens"),
                         out["raw"] if keep_raw else None)


def extract_graphs(codes: list[str], tokens: bool = False, keep_raw: bool = False,
                   validator_dir=DEFAULT_VALIDATOR_DIR, timeout_s: float = 600,
                   workers: int | None = None) -> list[ExtractResult]:
    """Extract a graph from each Mermaid string. Results are in input order.

    Unparseable code and unsupported types give ``graph=None`` with ``error`` set;
    callers that need "unparseable -> empty graph" do that themselves.
    """
    outs = run_extractor(codes, tokens, validator_dir, timeout_s, workers)
    return [graph_from_output(o, c, keep_raw) for o, c in zip(outs, codes)]
