"""Checks for diagrams that Mermaid accepts but reads differently from what the author meant
(docs/plans/structured/004b-data-checks.md).

Such diagrams parse, render and round-trip, so the gold graph is consistently wrong:
``Idle --> Select Product`` becomes a state ``Select``. ``check_row`` returns the names
of the issues one row has; ``scripts/check_data/check.py`` runs it on a whole dataset.
"""

from __future__ import annotations

import re
from collections import defaultdict

from deep_mermaid.graph.extract import ExtractResult, strip_styling
from deep_mermaid.graph.schema import Graph

ISSUES = (
    "state_multiword_name",   # `Idle --> Select Product`
    "class_capital_Class",    # `Class Member`: Mermaid ignores the line
    "class_multiword_name",   # `Librarian -- Manage Inventory`: Mermaid joins the words
    "state_semicolon",        # `[*] --> Green;`: the `;` becomes part of the name
    "state_pipe_label",       # `A -->|Approve| B`: flowchart edge syntax, the label becomes part of B's name
    "class_generic_angle",    # `+items: List<Item>`: Mermaid drops `<Item>` (generics are written `List~Item~`)
    "class_stray_end",        # a lone `end` line, which class diagrams don't have
    "punct_duplicate",        # two entities whose names differ only in case or punctuation
    "flow_id_relabelled",     # `A[Protons]` ... `A[Neutrons]`: the last label wins
    "lost_words",             # words of the code that reach no part of the graph, with nothing dropped
)

# --- state -------------------------------------------------------------------------

# `A --> B` or `A --> B : label`; the endpoints are the text around the arrow, before any `:`.
_STATE_EDGE = re.compile(r"^\s*(?!state\b|note\b|direction\b)([^\n:]*?)\s*-->\s*([^\n:]*?)\s*(?::.*)?$")


def state_endpoints(line: str) -> list[str]:
    m = _STATE_EDGE.match(line)
    return [x.strip() for x in m.groups()] if m else []


_PLAIN_NAME = re.compile(r"[A-Za-z_][\w'&/().-]*(?: [\w'&/().-]+)+")
STATE_PIPE = re.compile(r"-->\s*\|([^|\n]*)\|\s*")


def _multiword(name: str) -> bool:
    """A state name made of several plain words (other syntax, like `|label|` or `;`, is its own issue)."""
    return bool(_PLAIN_NAME.fullmatch(name)) and not name.startswith(("state ", "note "))


# --- class -------------------------------------------------------------------------

_CLASS_ARROW = r"(?:<\|--|--\|>|\*--|--\*|o--|--o|-->|<--|\.\.>|<\.\.|\.\.\|>|<\|\.\.|--|\.\.)"
_CARD = r'(?:"[^"]*"\s*)?'
CLASS_REL = re.compile(rf"^(\s*)([A-Za-z_][\w ]*?)(\s*{_CARD}{_CLASS_ARROW}\s*{_CARD})([A-Za-z_][\w ]*?)(\s*(?::.*)?)$")
CAPITAL_CLASS = re.compile(r"^(\s*)Class(\s+)(?=\w)", re.MULTILINE)

GENERIC_ANGLE = re.compile(r"(?<![<\w-])([A-Za-z_]\w*)<([A-Za-z_][\w, ~]*)>")  # List<Item>, not <<interface>>

# --- flowchart -----------------------------------------------------------------------

# A node definition `ID[label]`, `ID(label)`, `ID{label}`, ... The ID has no `-`, so arrows aren't read as IDs.
_FLOW_DEF = re.compile(r"(?<![\w-])([A-Za-z_]\w*)\s*(?:\[\[|\(\(|\{\{|\[|\(|\{)\s*\"?([^\]\)\}\"\n]+?)\"?\s*(?:\]\]|\)\)|\}\}|\]|\)|\})")

# --- lost words ------------------------------------------------------------------------

_WORD = re.compile(r"[A-Za-z][A-Za-z0-9_]*")
# Arrow pieces glued to names: sequence `--x` / `-)`, class `o--` / `--o`, ER `|o` / `o{`; then runs of arrow characters.
_ARROW_LETTERS = re.compile(r"-+[x)](?=[\w\s])|(?<![\w])o(?=--)|(?<=--)o(?![\w])")
_ER_CARD = re.compile(r"(?<![\w])[|}{o]{1,2}(?:--|\.\.)[|}{o]{1,2}(?![\w])")  # `||--o{`, `o{--||`
_ARROWS = re.compile(r"[-.=<>|*+~]{2,}")
_INIT = re.compile(r"%%\{.*?\}%%", re.S)
KEYWORDS = {  # Mermaid syntax words, never content
    "flowchart": "graph flowchart td tb bt rl lr subgraph end direction",
    "stateDiagram": "statediagram v2 state as direction tb lr end",
    "sequenceDiagram": "sequencediagram participant actor as activate deactivate loop alt else opt par and "
                       "critical break rect end autonumber rgb rgba",
    "classDiagram": "classdiagram class direction tb lr",
    "erDiagram": "erdiagram",
    "gantt": "gantt title dateformat section after excludes axisformat todaymarker tickinterval weekday "
             "done active crit milestone",
    "mindmap": "mindmap root",
}
KEYWORDS = {t: set(w.split()) for t, w in KEYWORDS.items()}


def _graph_words(g: Graph) -> set[str]:
    parts = [f"{k} {v}" for k, v in g.attrs.items()]
    for e in g.entities:
        parts += [e.label or "", e.id or ""] + [f"{k} {v}" for k, v in e.attrs.items()]
    for r in g.relations:
        parts += [r.label or ""] + [f"{k} {v}" for k, v in r.attrs.items()]
    return {w.lower() for w in _WORD.findall(" ".join(parts))}


def lost_words(code: str, diagram_type: str, result: ExtractResult) -> list[str]:
    """Words of the code that appear nowhere in the graph. Empty when the extractor dropped a
    counted feature (a duplicate relation, a note, ...), since those explain a loss."""
    if result.graph is None or any(result.dropped.values()):
        return []
    code, _ = strip_styling(code, diagram_type)
    code = _INIT.sub("", code)
    if diagram_type == "erDiagram":
        code = _ER_CARD.sub(" ", code)
    code = _ARROWS.sub(" ", _ARROW_LETTERS.sub(" ", code))
    have = _graph_words(result.graph)
    skip = KEYWORDS.get(diagram_type, set())
    return sorted({w for w in _WORD.findall(code) if w.lower() not in have and w.lower() not in skip})


# --- all checks ------------------------------------------------------------------------

def _norm(s: str) -> str:
    return re.sub(r"[^a-z0-9]", "", s.lower())


def check_row(code: str, diagram_type: str, result: ExtractResult) -> list[str]:
    """Names of the issues (from ``ISSUES``) this row has; empty when it looks fine."""
    found = []
    lines = code.split("\n")
    if diagram_type == "stateDiagram":
        ends = [x for ln in lines for x in state_endpoints(ln)]
        if any(_multiword(x) for x in ends):
            found.append("state_multiword_name")
        if any(re.search(r"\S;\s*(\S|$)", ln) and "-->" in ln for ln in lines):
            found.append("state_semicolon")
        if STATE_PIPE.search(code):
            found.append("state_pipe_label")
    if diagram_type == "classDiagram":
        if CAPITAL_CLASS.search(code):
            found.append("class_capital_Class")
        if any((m := CLASS_REL.match(ln)) and (" " in m.group(2).strip() or " " in m.group(4).strip()) for ln in lines):
            found.append("class_multiword_name")
        if GENERIC_ANGLE.search(code):
            found.append("class_generic_angle")
        if any(ln.strip() == "end" for ln in lines):
            found.append("class_stray_end")
    if diagram_type == "flowchart":
        labels = defaultdict(set)
        for i, lab in _FLOW_DEF.findall(code):
            labels[i].add(lab.strip())
        if any(len(v) > 1 for v in labels.values()):
            found.append("flow_id_relabelled")
    g = result.graph
    if g is not None:
        by = defaultdict(set)
        for e in g.entities:
            if e.label and e.kind not in ("message", "task", "block", "start", "end") and _norm(e.label):
                by[(e.kind, _norm(e.label))].add(e.label)
        if any(len(v) > 1 for v in by.values()) and "state_semicolon" not in found:
            found.append("punct_duplicate")
        if lost_words(code, diagram_type, result):
            found.append("lost_words")
    return found
