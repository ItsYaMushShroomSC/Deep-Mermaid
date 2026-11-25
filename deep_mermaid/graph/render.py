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


def render_state(g: Graph) -> str:
    n = len(g.entities)
    parent: dict[int, int] = {}
    for r in g.relations:
        if r.kind == "contains" and r.tgt not in parent:
            parent[r.tgt] = r.src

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


RENDERERS = {"flowchart": render_flowchart, "stateDiagram": render_state, "mindmap": render_mindmap}


def render(g: Graph) -> str:
    """Render a graph as Mermaid code, entities in canonical order."""
    if g.diagram_type not in RENDERERS:
        raise ValueError(f"no renderer for {g.diagram_type!r}")
    return RENDERERS[g.diagram_type](canonicalize(g))
