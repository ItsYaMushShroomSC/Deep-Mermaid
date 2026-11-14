"""Infer a canonical Mermaid diagram type from its code.

Pure function, no I/O. Used both for dataset labels (PR 2) and on generated
code to compute type accuracy (PR 4), so both sides are labelled identically.
"""

from __future__ import annotations

import re

# keyword (as written in Mermaid, without trailing ';') -> canonical name
CANONICAL_TYPES: dict[str, str] = {
    "graph": "flowchart",
    "flowchart": "flowchart",
    "flowchart-elk": "flowchart",
    "sequenceDiagram": "sequenceDiagram",
    "classDiagram": "classDiagram",
    "classDiagram-v2": "classDiagram",
    "stateDiagram": "stateDiagram",
    "stateDiagram-v2": "stateDiagram",
    "erDiagram": "erDiagram",
    "gantt": "gantt",
    "pie": "pie",
    "mindmap": "mindmap",
    "journey": "journey",
    "gitGraph": "gitGraph",
    "timeline": "timeline",
    "quadrantChart": "quadrantChart",
    "requirementDiagram": "requirementDiagram",
    "kanban": "kanban",
    "C4Context": "C4Context",
    "C4Container": "C4Container",
    "C4Component": "C4Component",
    "C4Dynamic": "C4Dynamic",
    "C4Deployment": "C4Deployment",
    "sankey-beta": "sankey",
    "xychart-beta": "xychart",
    "block-beta": "block",
    "packet-beta": "packet",
    "architecture-beta": "architecture",
}


def first_keyword(code: str) -> str:
    """Return the first Mermaid keyword, skipping fences, front matter,
    ``%%{init}%%`` directives and ``%%`` comments. Empty string if none."""
    lines = code.splitlines()
    i, n = 0, len(lines)
    in_front_matter = False
    in_directive = False
    while i < n:
        line = lines[i].strip()
        i += 1
        if in_directive:
            if "}%%" in line:
                in_directive = False
            continue
        if in_front_matter:
            if line == "---":
                in_front_matter = False
            continue
        if not line or line.startswith("```"):
            continue
        if line == "---":  # YAML front matter (only possible before content)
            in_front_matter = True
            continue
        if line.startswith("%%{"):
            if "}%%" not in line:
                in_directive = True
            continue
        if line.startswith("%%"):
            continue
        # Keyword ends at whitespace or ';' (e.g. "sequenceDiagram;participant A").
        return re.split(r"[\s;]", line, maxsplit=1)[0]
    return ""


def infer_diagram_type(code: str) -> str:
    kw = first_keyword(code)
    if not kw:
        return "other:empty"
    return CANONICAL_TYPES.get(kw, f"other:{kw}")
