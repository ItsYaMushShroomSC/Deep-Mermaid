"""Deterministic repairs for common syntax errors in Celiadraw/text-to-mermaid.

Each fixer takes Mermaid code and returns repaired code. build.py applies them
only to diagrams that fail to parse, so valid diagrams are never rewritten.
"""

from __future__ import annotations

import re

from deep_mermaid.data.diagram_types import infer_diagram_type


def strip_semis(code: str) -> str:
    """Drop trailing ';' on every line (invalid in class, ER and gantt diagrams)."""
    return re.sub(r"(?m);[ \t]*$", "", code)


def fix_class(code: str) -> str:
    """`Class X` -> `class X`, plus trailing ';'."""
    return strip_semis(re.sub(r"(?m)^(\s*)Class(\s)", r"\1class\2", code))


# --------------------------------------------------------------- flowchart

_ARROW = re.compile(r"(\s*(?:-->|---|-\.->|==>|--[ox]|<-->)(?:\|[^|]*\|)?\s*)")
_PLAIN = re.compile(r"^[A-Za-z0-9][\w .,'&/+-]*$")  # bare text node, no shape brackets
_QUOTE_SQ = re.compile(r'(?<![\[(])\[(?![\[(])([^\[\]"]*[()][^\[\]"]*)\](?!\])')
_QUOTE_CURLY = re.compile(r'(?<!\{)\{(?!\{)([^{}"]*[()][^{}"]*)\}')


def _node_id(name: str) -> str:
    return re.sub(r"\W+", "_", name.strip()).strip("_") or "node"


def _fix_flow_line(line: str, seen: set[str]) -> str:
    """Multi-word bare node names in edges -> `Id["Name"]` (bare `Id` after first use)."""
    if not _ARROW.search(line):
        return line
    indent = re.match(r"\s*", line).group(0)
    parts = _ARROW.split(line.strip().rstrip(";"))
    out = []
    for i, part in enumerate(parts):
        s = part.strip()
        if i % 2 == 0 and " " in s and _PLAIN.match(s):  # even parts are nodes, odd are arrows
            nid = _node_id(s)
            out.append(nid if nid in seen else f'{nid}["{s}"]')
            seen.add(nid)
        else:
            out.append(part)
    return indent + "".join(out)


def fix_flow(code: str) -> str:
    """Quote labels containing parentheses; give multi-word node names ids."""
    lines, seen = code.split("\n"), set()
    out = [lines[0].rstrip(";").rstrip()] if lines else []
    for ln in lines[1:]:
        ln = _QUOTE_SQ.sub(lambda m: f'["{m.group(1)}"]', ln)
        ln = _QUOTE_CURLY.sub(lambda m: f'{{"{m.group(1)}"}}', ln)
        out.append(_fix_flow_line(ln, seen))
    return "\n".join(out)


# ---------------------------------------------------------------------- ER

_CARD = r"(?:\|\||\|o|o\||\}o|o\{|\}\||\|\{)"
_REL = rf"^(\s*[\w-]+\s+{_CARD}(?:--|\.\.){_CARD}\s+[\w-]+)"


def fix_er(code: str) -> str:
    """Trailing ';', `List<X>` attribute types, unlabeled and multi-word-labeled relationships."""
    code = strip_semis(code)
    code = re.sub(r"(?m)(^\s+)(\w+)<(\w+)>(\s)", r"\1\2~\3~\4", code)
    code = re.sub(rf"(?m){_REL}\s*$", r'\1 : ""', code)
    code = re.sub(rf'(?m){_REL}\s*:\s*([^"\s][^"\n]*\s[^"\n]*?)\s*$', r'\1 : "\2"', code)
    return tidy_er_labels(code)


def tidy_er_labels(code: str) -> str:
    """`: " logs"` -> `: "logs"`: no padding inside quoted relationship labels."""
    return re.sub(r'(?m)(:\s*)"[ \t]+([^"\n]*?)[ \t]*"', r'\1"\2"', code)


FIXERS = {"classDiagram": fix_class, "erDiagram": fix_er, "gantt": strip_semis, "flowchart": fix_flow}


def apply_rules(code: str) -> str:
    """Repair `code` with the fixer for its diagram type (unchanged if there is none)."""
    fixer = FIXERS.get(infer_diagram_type(code))
    return fixer(code) if fixer else code
