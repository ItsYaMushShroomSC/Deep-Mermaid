"""Graph -> Mermaid code with fixed rules (plan 002, decision 11).

Deterministic and plain, not pretty: IDs are ``n{canonical index}``, labels are
quoted. Used for the round-trip check and the "predicted graph + rule-based
renderer" comparison; the learned renderer trains on renamed reference code
instead. Values outside the tables (e.g. a vocab's ``other``) fall back to a default.
"""

from __future__ import annotations

import re

from deep_mermaid.graph.canonical import canonicalize
from deep_mermaid.graph.schema import Graph

INDENT = "    "


def _q(label: str) -> str:
    return '"' + (label or "").replace('"', "#quot;") + '"'


# --- flowchart ----------------------------------------------------------------

FLOW_BRACKETS = {
    "rect": ("[", "]"), "round": ("(", ")"), "stadium": ("([", "])"), "subroutine": ("[[", "]]"),
    "cylinder": ("[(", ")]"), "circle": ("((", "))"), "doublecircle": ("(((", ")))"),
    "asymmetric": (">", "]"), "diamond": ("{", "}"), "hexagon": ("{{", "}}"),
    "lean_right": ("[/", "/]"), "lean_left": ("[\\", "\\]"),
    "trapezoid": ("[/", "\\]"), "inv_trapezoid": ("[\\", "/]"),
}
FLOW_OPEN = {"solid": "---", "dotted": "-.-", "thick": "==="}  # no arrowhead
FLOW_BODY = {"solid": "--", "dotted": "-.-", "thick": "=="}  # + head: -->, -.->, ==o, ...
FLOW_HEADS = {"arrow": (">", "<"), "circle": ("o", "o"), "cross": ("x", "x")}  # (end, start)
_SHAPE_NAME = re.compile(r"^[a-z][a-z0-9_-]*$")


def _flow_node(i: int, label: str, shape: str) -> str:
    if shape in FLOW_BRACKETS:
        o, c = FLOW_BRACKETS[shape]
        return f"n{i}{o}{_q(label)}{c}"
    if shape and shape != "other" and _SHAPE_NAME.match(shape):  # newer shapes only exist in @{ } syntax
        return f"n{i}@{{ shape: {shape}, label: {_q(label)} }}"
    return f"n{i}[{_q(label)}]"


def _flow_link(kind: str, head: str, both: bool) -> str:
    if kind == "invisible":
        return "~~~"
    kind = kind if kind in FLOW_BODY else "solid"
    if head not in FLOW_HEADS:  # open
        return FLOW_OPEN[kind]
    end, start = FLOW_HEADS[head]
    link = FLOW_BODY[kind] + end
    return (start + link) if both else link


def render_flowchart(g: Graph) -> str:
    lines = [f"flowchart {g.attrs.get('direction', 'TB')}"]
    children: dict[int, list[int]] = {}
    has_parent: set[int] = set()
    for r in g.relations:
        if r.kind == "contains" and r.tgt not in has_parent:
            children.setdefault(r.src, []).append(r.tgt)
            has_parent.add(r.tgt)

    def emit(i: int, depth: int) -> None:
        e = g.entities[i]
        pad = INDENT * depth
        if e.kind == "subgraph":
            lines.append(f"{pad}subgraph n{i}[{_q(e.label)}]")
            for c in sorted(children.get(i, [])):
                emit(c, depth + 1)
            lines.append(f"{pad}end")
        else:
            lines.append(pad + _flow_node(i, e.label, e.attrs.get("shape", "rect")))

    for i in range(len(g.entities)):
        if i not in has_parent:
            emit(i, 1)
    for r in g.relations:
        if r.kind == "contains":
            continue
        link = _flow_link(r.kind, r.attrs.get("head", "arrow"), bool(r.attrs.get("both_ends")))
        label = f"|{_q(r.label)}|" if r.label and r.kind != "invisible" else ""
        lines.append(f"{INDENT}n{r.src} {link}{label} n{r.tgt}")
    return "\n".join(lines)


# --- state ----------------------------------------------------------------------

_PLAIN_STATE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")


def _break_cycles(parent: dict[int, int]) -> dict[int, int]:
    """Drop each `contains` edge that closes a cycle, so walking up from any entity ends.

    Gold graphs have no cycles, but a predicted graph can (A contains B, B contains A),
    and an unchecked walk up then loops forever while its list grows.
    """
    parent = dict(parent)
    for start in sorted(parent):
        path, seen, i = [], set(), start
        while i in parent and i not in seen:
            path.append(i)
            seen.add(i)
            i = parent[i]
        if i in seen:
            del parent[path[-1]]  # the edge path[-1] -> i closes the cycle
    return parent


def render_state(g: Graph) -> str:
    n = len(g.entities)
    parent: dict[int, int] = {}
    for r in g.relations:
        if r.kind == "contains" and r.tgt not in parent:
            parent[r.tgt] = r.src
    parent = _break_cycles(parent)

    # Plain states are written under their label; everything else as n{i}.
    names: dict[int, str] = {}
    used: set[str] = set()
    for i, e in enumerate(g.entities):
        plain = (e.kind in ("state", "composite") and e.attrs.get("shape", "default") == "default"
                 and _PLAIN_STATE.match(e.label or "") and e.label not in used
                 and not re.fullmatch(r"n\d+", e.label))
        names[i] = e.label if plain else f"n{i}"
        used.add(names[i])

    def ref(i: int) -> str:
        return "[*]" if g.entities[i].kind in ("start", "end") else names[i]

    def chain(i: int | None) -> list[int | None]:
        out: list[int | None] = []
        while i is not None:
            out.append(i)
            i = parent.get(i)
        return out + [None]

    def scope_of(r) -> int | None:  # where a transition must be written
        a, b = g.entities[r.src], g.entities[r.tgt]
        if a.kind in ("start", "end"):
            return parent.get(r.src)
        if b.kind in ("start", "end"):
            return parent.get(r.tgt)
        up = chain(parent.get(r.src))
        return next(s for s in chain(parent.get(r.tgt)) if s in up)

    transitions: dict[int | None, list] = {}
    for r in g.relations:
        if r.kind != "contains":
            transitions.setdefault(scope_of(r), []).append(r)
    kids: dict[int | None, list[int]] = {}
    for i in range(n):
        kids.setdefault(parent.get(i), []).append(i)

    # Mermaid puts a state in the scope where it is first mentioned. So each scope
    # declares its plain states first, and sibling composite blocks are ordered so
    # a block comes before any block whose transitions mention a state inside it.
    mentions: dict[int | None, set[int]] = {}
    for scope, rs in transitions.items():
        ends = {x for r in rs for x in (r.src, r.tgt)}
        s = scope
        while True:
            mentions.setdefault(s, set()).update(ends)
            if s is None:
                break
            s = parent.get(s)
    declared: dict[int, set[int]] = {}
    for i, e in enumerate(g.entities):
        if e.kind in ("state", "composite"):
            for s in chain(parent.get(i))[:-1]:
                declared.setdefault(s, set()).add(i)

    def block_order(blocks: list[int]) -> list[int]:
        deps = {b: {a for a in blocks if a != b and mentions.get(b, set()) & declared.get(a, set())}
                for b in blocks}
        out, left = [], list(blocks)
        while left:
            ready = [b for b in left if not deps[b] & set(left)]
            out.append((ready or left)[0])  # a dependency cycle falls back to canonical order
            left.remove(out[-1])
        return out

    lines = ["stateDiagram-v2"]
    if g.attrs.get("direction", "TB") != "TB":
        lines.append(f"{INDENT}direction {g.attrs['direction']}")

    def header(i: int) -> str:
        e = g.entities[i]
        shape = e.attrs.get("shape", "default")
        if shape in ("choice", "fork", "join"):
            return f"state {names[i]} <<{shape}>>"
        brace = " {" if e.kind == "composite" else ""
        if names[i] == e.label:
            return ("state " if brace else "") + names[i] + brace
        return f"state {_q(e.label)} as {names[i]}{brace}"

    def emit(scope: int | None, depth: int) -> None:
        pad = INDENT * depth
        children = kids.get(scope, [])
        for i in children:
            if g.entities[i].kind == "state":
                lines.append(pad + header(i))
        for i in block_order([i for i in children if g.entities[i].kind == "composite"]):
            lines.append(pad + header(i))
            emit(i, depth + 1)
            lines.append(f"{pad}}}")
        for k, i in enumerate(block_order([i for i in children if g.entities[i].kind == "region"])):
            if k:
                lines.append(f"{pad}--")
            emit(i, depth)  # a region's lines sit directly inside its composite
        for r in transitions.get(scope, []):
            label = f" : {r.label}" if r.label else ""
            lines.append(f"{pad}{ref(r.src)} --> {ref(r.tgt)}{label}")

    emit(None, 1)
    return "\n".join(lines)


# --- mindmap ------------------------------------------------------------------

MINDMAP_BRACKETS = {"square": ("[", "]"), "round": ("(", ")"), "circle": ("((", "))"),
                    "cloud": (")", "("), "bang": ("))", "(("), "hexagon": ("{{", "}}")}


def render_mindmap(g: Graph) -> str:
    children: dict[int, list[int]] = {}
    has_parent: set[int] = set()
    for r in g.relations:
        if r.kind == "child" and r.tgt not in has_parent:
            children.setdefault(r.src, []).append(r.tgt)
            has_parent.add(r.tgt)
    lines = ["mindmap"]

    def emit(i: int, depth: int) -> None:
        e = g.entities[i]
        pad = "  " * (depth + 1)
        shape = e.attrs.get("shape", "default")
        if shape in MINDMAP_BRACKETS:
            o, c = MINDMAP_BRACKETS[shape]
            lines.append(f"{pad}n{i}{o}{_q(e.label)}{c}")
        else:
            lines.append(pad + (e.label or f"n{i}"))
        for c in sorted(children.get(i, [])):
            emit(c, depth + 1)

    roots = [i for i in range(len(g.entities)) if i not in has_parent]
    if roots:
        emit(roots[0], 0)  # a mindmap has one root; extra roots can't be drawn
    return "\n".join(lines)


# --- sequence ---------------------------------------------------------------------

SEQ_ARROWS = {"solid": "->>", "dotted": "-->>", "solid_cross": "-x", "dotted_cross": "--x", "solid_open": "->",
              "dotted_open": "-->", "solid_async": "-)", "dotted_async": "--)", "solid_both": "<<->>",
              "dotted_both": "<<-->>"}
SEQ_SECTIONS = ("else", "and", "option")
_PLAIN_NAME = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
# Names that read as sequence keywords must be written as aliases (`participant n3 as Participant`).
_SEQ_KEYWORDS = {"participant", "actor", "loop", "alt", "else", "opt", "par", "and", "critical", "option",
                 "break", "rect", "end", "note", "over", "box", "autonumber", "activate", "deactivate",
                 "title", "create", "destroy", "links", "link", "properties", "details", "as"}


def _chain_order(g: Graph, kind: str, members: list[int]) -> list[int]:
    """Follow `kind` relations (next/order) from the member with no predecessor."""
    nxt = {r.src: r.tgt for r in g.relations if r.kind == kind}
    has_prev = {r.tgt for r in g.relations if r.kind == kind}
    out, seen = [], set()
    for start in [i for i in members if i not in has_prev] + members:  # leftovers keep canonical order
        i = start
        while i is not None and i not in seen and i in members:
            out.append(i)
            seen.add(i)
            i = nxt.get(i)
    return out


def render_sequence(g: Graph) -> str:
    n = len(g.entities)
    parts = [i for i in range(n) if g.entities[i].kind in ("participant", "actor")]
    msgs = [i for i in range(n) if g.entities[i].kind == "message"]
    parent = _break_cycles({r.tgt: r.src for r in g.relations if r.kind == "contains"})
    ends: dict[int, dict[str, int]] = {}
    for r in g.relations:
        if r.kind in ("from", "to", "self"):
            ends.setdefault(r.src, {})[r.kind] = r.tgt

    names: dict[int, str] = {}
    used: set[str] = set()
    lines = ["sequenceDiagram"]
    if g.attrs.get("autonumber"):
        lines.append(f"{INDENT}autonumber")
    for i in _chain_order(g, "order", parts):
        e = g.entities[i]
        word = "actor" if e.kind == "actor" else "participant"
        if (_PLAIN_NAME.match(e.label or "") and e.label not in used and not re.fullmatch(r"n\d+", e.label)
                and e.label.lower() not in _SEQ_KEYWORDS):
            names[i] = e.label
            lines.append(f"{INDENT}{word} {e.label}")
        else:
            names[i] = f"n{i}"
            lines.append(f"{INDENT}{word} n{i} as {e.label}")
        used.add(names[i])

    def blocks_of(i: int) -> list[int]:  # enclosing blocks, outermost first
        out = []
        while i in parent:
            i = parent[i]
            out.append(i)
        return out[::-1]

    def is_section(i: int) -> bool:
        return g.entities[i].attrs.get("block_type") in SEQ_SECTIONS

    open_: list[int] = []

    def depth() -> int:
        return 1 + sum(1 for b in open_ if not is_section(b))

    def close() -> None:
        b = open_.pop()
        if not is_section(b):
            lines.append(INDENT * depth() + "end")

    for m in _chain_order(g, "next", msgs):
        want = blocks_of(m)
        while open_ and (len(open_) > len(want) or open_[-1] != want[len(open_) - 1]):
            close()
        for b in want[len(open_):]:
            e = g.entities[b]
            pad = INDENT * (depth() - (1 if is_section(b) else 0))
            kw = e.attrs.get("block_type", "rect")
            lines.append(f"{pad}{kw} {e.label}".rstrip())
            open_.append(b)
        e = ends.get(m, {})
        src = e.get("self", e.get("from"))
        tgt = e.get("self", e.get("to"))
        if src is None or tgt is None:
            continue
        arrow = SEQ_ARROWS.get(g.entities[m].attrs.get("arrow"), "->>")
        lines.append(f"{INDENT * depth()}{names[src]}{arrow}{names[tgt]}: {g.entities[m].label}".rstrip())
    while open_:
        close()
    return "\n".join(lines)


# --- class ----------------------------------------------------------------------

CLASS_ARROWS = {"inheritance": "--|>", "realization": "..|>", "composition": "--*", "aggregation": "--o",
                "association": "-->", "dependency": "..>", "link": "--", "dashed_link": "..", "lollipop": "--()"}


def render_class(g: Graph) -> str:
    lines = ["classDiagram"]
    if g.attrs.get("direction", "TB") != "TB":
        lines.append(f"{INDENT}direction {g.attrs['direction']}")
    for e in g.entities:
        ann = e.attrs.get("annotation", "none")
        members = [x for x in (e.attrs.get("members") or "").split("\n") if x.strip()]
        if (ann and ann not in ("none", "other")) or members:
            lines.append(f"{INDENT}class {e.label} {{")
            if ann and ann not in ("none", "other"):
                lines.append(f"{INDENT * 2}<<{ann}>>")
            lines += [f"{INDENT * 2}{x}" for x in members]
            lines.append(f"{INDENT}}}")
        else:
            lines.append(f"{INDENT}class {e.label}")
    for r in g.relations:
        cs, ct = r.attrs.get("card_src", "none"), r.attrs.get("card_tgt", "none")
        a = g.entities[r.src].label + (f' "{cs}"' if cs not in ("none", "other", "") else "")
        b = (f'"{ct}" ' if ct not in ("none", "other", "") else "") + g.entities[r.tgt].label
        label = f" : {r.label}" if r.label else ""
        lines.append(f"{INDENT}{a} {CLASS_ARROWS.get(r.kind, '--')} {b}{label}")
    return "\n".join(lines)


# --- ER -------------------------------------------------------------------------

ER_LEFT = {"only_one": "||", "zero_or_one": "|o", "zero_or_more": "}o", "one_or_more": "}|"}
ER_RIGHT = {"only_one": "||", "zero_or_one": "o|", "zero_or_more": "o{", "one_or_more": "|{"}
_ER_PLAIN = re.compile(r"^[A-Za-z_][A-Za-z0-9_-]*$")
_ER_KEYWORDS = {"class", "classdef", "style", "direction", "erdiagram", "acctitle", "accdescr", "title"}


def _er_name(name: str) -> str:
    """Quote entity names that aren't plain words or read as ER keywords (`"CLASS"`)."""
    return name if _ER_PLAIN.match(name) and name.lower() not in _ER_KEYWORDS else _q(name)


def render_er(g: Graph) -> str:
    lines = ["erDiagram"]
    if g.attrs.get("direction", "TB") != "TB":
        lines.append(f"{INDENT}direction {g.attrs['direction']}")
    linked = {x for r in g.relations for x in (r.src, r.tgt)}
    for i, e in enumerate(g.entities):
        attrs = [x for x in (e.attrs.get("attributes") or "").split("\n") if x.strip()]
        if attrs:
            lines.append(f"{INDENT}{_er_name(e.label)} {{")
            lines += [f"{INDENT * 2}{x}" for x in attrs]
            lines.append(f"{INDENT}}}")
        elif i not in linked:
            lines.append(f"{INDENT}{_er_name(e.label)}")
    for r in g.relations:
        line = "--" if r.attrs.get("identifying", True) else ".."
        rel = ER_LEFT.get(r.attrs.get("card_src"), "||") + line + ER_RIGHT.get(r.attrs.get("card_tgt"), "o{")
        a, b = _er_name(g.entities[r.src].label), _er_name(g.entities[r.tgt].label)
        lines.append(f"{INDENT}{a} {rel} {b} : {_q(r.label)}")
    return "\n".join(lines)


# --- gantt ------------------------------------------------------------------------

GANTT_TAGS = ("done", "active", "crit", "milestone")


def render_gantt(g: Graph) -> str:
    n = len(g.entities)
    lines = ["gantt"]
    for key in ("title", "dateFormat", "excludes"):
        if g.attrs.get(key) and g.attrs[key] != "other":
            lines.append(f"{INDENT}{key} {g.attrs[key]}")
    section_of = {r.tgt: r.src for r in g.relations if r.kind == "contains"}
    after: dict[int, list[int]] = {}
    for r in g.relations:
        if r.kind == "after":
            after.setdefault(r.src, []).append(r.tgt)
    referenced = {t for ts in after.values() for t in ts}
    tasks = [i for i in range(n) if g.entities[i].kind == "task"]
    current = None
    for i in _chain_order(g, "next", tasks):
        sec = section_of.get(i)
        if sec is not None and sec != current:
            lines.append(f"{INDENT}section {g.entities[sec].label}")
            current = sec
        e = g.entities[i]
        timing = [x.strip() for x in (e.attrs.get("timing") or "").split(",") if x.strip()]
        parts = [t for t in GANTT_TAGS if e.attrs.get(t) is True]
        if i in after:
            body = [f"after {' '.join(f'n{j}' for j in sorted(after[i]))}"] + timing[-1:]
        else:
            body = timing
        # Mermaid reads 3+ items as id, start, end: write an ID when the task is referenced
        # (needs start + end), or when there are more than 2 items (else the first becomes the ID).
        if (i in referenced and len(body) == 2) or len(body) > 2:
            parts.append(f"n{i}")
        parts += body
        lines.append(f"{INDENT}{e.label} :{', '.join(parts)}")
    return "\n".join(lines)


RENDERERS = {"flowchart": render_flowchart, "stateDiagram": render_state, "mindmap": render_mindmap,
             "sequenceDiagram": render_sequence, "classDiagram": render_class, "erDiagram": render_er,
             "gantt": render_gantt}


def render(g: Graph) -> str:
    """Render a graph as Mermaid code, entities in canonical order."""
    if g.diagram_type not in RENDERERS:
        raise ValueError(f"no renderer for {g.diagram_type!r}")
    return RENDERERS[g.diagram_type](canonicalize(g))
