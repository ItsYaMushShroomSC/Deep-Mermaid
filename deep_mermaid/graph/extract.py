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

SUPPORTED_TYPES = ("flowchart", "stateDiagram", "mindmap", "sequenceDiagram", "classDiagram", "erDiagram", "gantt")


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
    "sequenceDiagram": [
        ("note", re.compile(r"^\s*note\s+(left\s+of|right\s+of|over)\s.*$", re.IGNORECASE)),
        ("activation", re.compile(r"^\s*(activate|deactivate)\s+\S+\s*;?\s*$")),
    ],
    "classDiagram": [
        ("note", re.compile(r"^\s*note\s.*$")),
        ("classDef", re.compile(r"^\s*classDef\s.*$")),
        ("style", re.compile(r"^\s*style\s+\S+\s+[\w-]+\s*:.*$")),
        ("cssClass", re.compile(r"^\s*cssClass\s.*$")),
        ("click", re.compile(r"^\s*(click|callback|link)\s+\S+.*$")),
    ],
    "erDiagram": [
        ("classDef", re.compile(r"^\s*classDef\s.*$")),
        ("class", re.compile(r"^\s*class\s+[\w,\s-]+\s+[\w-]+\s*;?\s*$")),
        ("style", re.compile(r"^\s*style\s+\S+\s+[\w-]+\s*:.*$")),
    ],
    "gantt": [
        ("gantt_display", re.compile(r"^\s*(axisFormat|tickInterval|todayMarker|weekday|includes|"
                                     r"inclusiveEndDates|topAxis|displayMode)\b.*$")),
        ("click", re.compile(r"^\s*click\s+\S+.*$")),
    ],
}
_COMMENT = re.compile(r"^\s*%%.*$")
# `A->>+B` / `B-->>-A`: activation suffixes, only before the message text.
_SEQ_ACTIVATION = re.compile(r"(<<-{1,2}>>|-{1,2}(?:>>|>|x|\)))\s*[+-]")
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
        if diagram_type in ("flowchart", "stateDiagram", "classDiagram", "erDiagram"):
            line, k = _CLASS_SHORTHAND.subn("", line)
            counts["class"] += k
        if diagram_type == "sequenceDiagram":
            head, sep, text = line.partition(":")
            head, k = _SEQ_ACTIVATION.subn(lambda m: m.group(1), head)
            counts["activation"] += k
            line = head + sep + text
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


# --- sequence -------------------------------------------------------------------

# Mermaid's sequenceDb LINETYPE codes.
SEQ_ARROWS = {0: "solid", 1: "dotted", 3: "solid_cross", 4: "dotted_cross", 5: "solid_open", 6: "dotted_open",
              24: "solid_async", 25: "dotted_async", 33: "solid_both", 34: "dotted_both"}
SEQ_BLOCKS = {10: "loop", 12: "alt", 15: "opt", 19: "par", 22: "rect", 27: "critical", 30: "break", 32: "par_over"}
SEQ_SECTIONS = {13: "else", 20: "and", 28: "option"}  # later sections of alt / par / critical
SEQ_ENDS = {11, 14, 16, 21, 23, 29, 31}
SEQ_SKIPPED = {2, 17, 18}  # notes, activations: counted by strip_styling


def from_raw_sequence(raw: dict) -> tuple[Graph, Counter]:
    b = _Builder()
    entities: list[Entity] = []
    index: dict[str, int] = {}
    for a in raw["actors"]:
        index[a["name"]] = len(entities)
        kind = "actor" if a.get("type") == "actor" else "participant"
        entities.append(Entity(kind, decode_label(a.get("description") or a["name"]), {}, a["name"]))
    for i in range(1, len(entities)):  # left-to-right column order (plan 003, decision 4)
        b.add(i - 1, i, "order")

    stack: list[int] = []  # open blocks and sections
    prev_msg: int | None = None
    autonumber = False

    def new(kind: str, label: str, attrs: dict) -> int:
        i = len(entities)
        entities.append(Entity(kind, decode_label(label), attrs, f"{kind}{i}"))
        if stack:
            b.add(stack[-1], i, "contains")
        return i

    for m in raw["messages"]:
        t = m["type"]
        if t in SEQ_ARROWS:
            i = new("message", m.get("message") or "", {"arrow": SEQ_ARROWS[t]})
            src, dst = index.get(m.get("from")), index.get(m.get("to"))
            if src is None or dst is None:
                b.dropped["unknown_participant"] += 1
            elif src == dst:
                b.add(i, src, "self")  # one relation: from and to the same participant would collide
            else:
                b.add(i, src, "from")
                b.add(i, dst, "to")
            if prev_msg is not None:
                b.add(prev_msg, i, "next")
            prev_msg = i
        elif t in SEQ_BLOCKS:
            stack.append(new("block", m.get("message") or "", {"block_type": SEQ_BLOCKS[t]}))
        elif t in SEQ_SECTIONS:
            if stack and entities[stack[-1]].attrs["block_type"] in SEQ_SECTIONS.values():
                stack.pop()  # the previous section of the same block ends here
            stack.append(new("block", m.get("message") or "", {"block_type": SEQ_SECTIONS[t]}))
        elif t in SEQ_ENDS:
            if stack and entities[stack[-1]].attrs["block_type"] in SEQ_SECTIONS.values():
                stack.pop()
            if stack:
                stack.pop()
        elif t == 26:
            autonumber = True
        elif t not in SEQ_SKIPPED:
            b.dropped[f"line_type_{t}"] += 1
    if raw.get("boxes"):
        b.dropped["box"] += 1
    if raw.get("created") or raw.get("destroyed"):
        b.dropped["create_destroy"] += 1
    return Graph("sequenceDiagram", {"autonumber": autonumber}, entities, b.relations), b.dropped


# --- class ----------------------------------------------------------------------

CLASS_MARKERS = {0: "aggregation", 1: "extension", 2: "composition", 3: "arrow", 4: "lollipop"}
CLASS_KINDS = {  # (marker at tgt, dotted line) -> relation kind
    ("extension", False): "inheritance", ("extension", True): "realization",
    ("composition", False): "composition", ("composition", True): "composition",
    ("aggregation", False): "aggregation", ("aggregation", True): "aggregation",
    ("arrow", False): "association", ("arrow", True): "dependency",
    ("lollipop", False): "lollipop", ("lollipop", True): "lollipop",
    (None, False): "link", (None, True): "dashed_link",
}


def _member_line(m: dict) -> str:
    return f"{m['visibility']}{m['id']}{m['classifier']}"


def _method_line(m: dict) -> str:
    ret = f" {m['returnType']}" if m.get("returnType") else ""
    return f"{m['visibility']}{m['id']}({m['parameters']}){m['classifier']}{ret}"


def from_raw_class(raw: dict) -> tuple[Graph, Counter]:
    b = _Builder()
    entities: list[Entity] = []
    index: dict[str, int] = {}
    for c in raw["classes"]:
        index[c["id"]] = len(entities)
        anns = c.get("annotations") or []
        if len(anns) > 1:
            b.dropped["extra_annotation"] += 1
        if c.get("type"):
            b.dropped["generic"] += 1
        members = "\n".join([_member_line(m) for m in c["members"]] + [_method_line(m) for m in c["methods"]])
        entities.append(Entity("class", decode_label(c.get("label") or c["id"]),
                               {"annotation": anns[0] if anns else "none", "members": members}, c["id"]))
    for r in raw["relations"]:
        if r["id1"] not in index or r["id2"] not in index:
            b.dropped["unknown_endpoint"] += 1
            continue
        m1 = CLASS_MARKERS.get(r["type1"]) if r["type1"] != "none" else None
        m2 = CLASS_MARKERS.get(r["type2"]) if r["type2"] != "none" else None
        t1 = "" if r["title1"] == "none" else r["title1"]
        t2 = "" if r["title2"] == "none" else r["title2"]
        # Normalize direction (plan 003, decision 8): tgt is the end with the marker.
        if m1 and not m2:
            src, tgt, marker, cs, ct = r["id2"], r["id1"], m1, t2, t1
        else:
            if m1 and m2:
                b.dropped["two_ended"] += 1
            src, tgt, marker, cs, ct = r["id1"], r["id2"], m2, t1, t2
        kind = CLASS_KINDS[(marker, r["lineType"] == 1)]
        b.add(index[src], index[tgt], kind, decode_label(r.get("title") or ""),
              {"card_src": cs or "none", "card_tgt": ct or "none"})
    if raw.get("namespaces"):
        b.dropped["namespace"] += 1
    return Graph("classDiagram", {"direction": raw.get("direction") or "TB"}, entities, b.relations), b.dropped


# --- ER ---------------------------------------------------------------------------

ER_CARDS = {"ONLY_ONE": "only_one", "ZERO_OR_ONE": "zero_or_one", "ZERO_OR_MORE": "zero_or_more",
            "ONE_OR_MORE": "one_or_more"}


def _er_attribute_line(a: dict) -> str:
    parts = [a["type"], a["name"], ",".join(a.get("keys") or []), f'"{a["comment"]}"' if a.get("comment") else ""]
    return " ".join(p for p in parts if p)


def from_raw_er(raw: dict) -> tuple[Graph, Counter]:
    b = _Builder()
    entities: list[Entity] = []
    index: dict[str, int] = {}
    for e in raw["entities"]:
        index[e["id"]] = len(entities)
        if e.get("alias"):
            b.dropped["alias"] += 1
        attrs = "\n".join(_er_attribute_line(a) for a in e["attributes"])
        entities.append(Entity("entity", decode_label(e["name"]), {"attributes": attrs}, e["name"]))
    for r in raw["relationships"]:
        if r["a"] not in index or r["b"] not in index:
            b.dropped["unknown_endpoint"] += 1
            continue
        card = lambda c: ER_CARDS.get(c, (c or "none").lower())  # noqa: E731
        # Mermaid's cardA is the symbol next to entity B, and cardB the one next to A.
        b.add(index[r["a"]], index[r["b"]], "relationship", decode_label(r.get("role") or ""),
              {"card_src": card(r["cardB"]), "card_tgt": card(r["cardA"]),
               "identifying": r.get("relType") == "IDENTIFYING"})
    return Graph("erDiagram", {"direction": raw.get("direction") or "TB"}, entities, b.relations), b.dropped


# --- gantt ------------------------------------------------------------------------

GANTT_TAGS = ("done", "active", "crit", "milestone")
_GANTT_ALL_TAGS = set(GANTT_TAGS) | {"vert"}


def split_task_data(data: str) -> dict:
    """Split a gantt task's data (`:done, t1, after a b, 3d`) the way Mermaid reads it:
    leading tags, then 1 item = end, 2 = start + end, 3 = id + start + end."""
    items = [x.strip() for x in (data or "").lstrip(":").split(",")]
    items = [x for x in items if x] or []
    tags = []
    while items and items[0] in _GANTT_ALL_TAGS:
        tags.append(items.pop(0))
    tid = start = end = None
    if len(items) >= 3:
        tid, start, end = items[0], items[1], ", ".join(items[2:])
    elif len(items) == 2:
        start, end = items
    elif len(items) == 1:
        end = items[0]
    after = start.split()[1:] if start and (start == "after" or start.startswith("after ")) else []
    return {"tags": tags, "id": tid, "start": None if after else start, "end": end, "after": after}


def from_raw_gantt(raw: dict) -> tuple[Graph, Counter]:
    b = _Builder()
    entities: list[Entity] = []
    by_id: dict[str, int] = {}
    pending_after: list[tuple[int, list[str]]] = []
    section: int | None = None
    section_name: str | None = None
    prev: int | None = None
    for t in raw["tasks"]:
        if t.get("section") != section_name:
            section_name = t.get("section")
            section = None
            if section_name is not None:
                section = len(entities)
                entities.append(Entity("section", decode_label(section_name), {}, f"section{section}"))
        d = split_task_data(t.get("data", ""))
        if "vert" in d["tags"]:
            b.dropped["vert"] += 1
        timing = ", ".join(x for x in (d["start"], d["end"]) if x)
        attrs = {"timing": timing, **{tag: tag in d["tags"] for tag in GANTT_TAGS}}
        i = len(entities)
        entities.append(Entity("task", decode_label((t.get("descr") or "").strip()), attrs, d["id"]))
        if d["id"]:
            by_id[d["id"]] = i
        if section is not None:
            b.add(section, i, "contains")
        if prev is not None:
            b.add(prev, i, "next")
        prev = i
        if d["after"]:
            pending_after.append((i, d["after"], d["end"]))
    for i, refs, end in pending_after:  # task -> its prerequisite (never the same pair as `next`)
        known = [ref for ref in refs if ref in by_id]
        b.dropped["unknown_after"] += len(refs) - len(known)
        if not known:  # `after a2` with no task a2: keep it as plain timing text, so the task keeps a start
            entities[i].attrs["timing"] = ", ".join(x for x in ("after " + " ".join(refs), end) if x)
        for ref in known:
            b.add(i, by_id[ref], "after")
    attrs = {"title": decode_label(raw.get("title") or ""), "dateFormat": raw.get("dateFormat") or "",
             "excludes": ", ".join(raw.get("excludes") or [])}
    return Graph("gantt", attrs, entities, b.relations), b.dropped


FROM_RAW = {"flowchart": from_raw_flowchart, "stateDiagram": from_raw_state, "mindmap": from_raw_mindmap,
            "sequenceDiagram": from_raw_sequence, "classDiagram": from_raw_class, "erDiagram": from_raw_er,
            "gantt": from_raw_gantt}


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
