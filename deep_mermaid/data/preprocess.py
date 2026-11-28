"""Normalize raw dataset rows into Examples, filter by type, dedupe.

Every step logs how many rows it dropped and why, and adds those counts to an
optional ``drops`` dict so ``inspect_data.py`` can report them.
"""

from __future__ import annotations

import hashlib
import logging
import re
from collections import Counter
from typing import Iterable, Optional

from deep_mermaid.config import DatasetSpec
from deep_mermaid.contracts import Example
from deep_mermaid.data.diagram_types import infer_diagram_type

log = logging.getLogger(__name__)

_FENCE_RE = re.compile(r"^\s*```[ \t]*(?:mermaid)?[ \t]*\n(.*?)\n\s*```\s*$", re.S | re.I)
_INIT_RE = re.compile(r"^\s*%%\{.*?\}%%[ \t]*\n?", re.S | re.M)


def normalize_code(code: str, strip_init_directives: bool = False) -> str:
    """Unwrap a markdown fence, unify newlines, strip trailing whitespace per
    line and surrounding blank lines. Leading indentation is never touched."""
    code = code.replace("\r\n", "\n").replace("\r", "\n")
    m = _FENCE_RE.match(code)
    if m:
        code = m.group(1)
    if strip_init_directives:
        code = _INIT_RE.sub("", code)
    lines = [ln.rstrip() for ln in code.split("\n")]
    while lines and not lines[0]:
        lines.pop(0)
    while lines and not lines[-1]:
        lines.pop()
    return "\n".join(lines)


def normalize_text(text: str) -> str:
    return " ".join(text.split())


def example_id(source: str, text: str, code: str) -> str:
    return hashlib.sha1(f"{source}\x00{text}\x00{code}".encode("utf-8")).hexdigest()[:12]


def _record(drops: Optional[dict], step: str, reasons: Counter) -> None:
    total = sum(reasons.values())
    if total:
        detail = ", ".join(f"{k}={v}" for k, v in reasons.most_common())
        log.info("%s: dropped %d (%s)", step, total, detail)
    if drops is not None:
        for k, v in reasons.items():
            if v:
                drops[f"{step}/{k}"] = drops.get(f"{step}/{k}", 0) + v


def build_examples(
    rows: Iterable[dict],
    spec: DatasetSpec,
    strip_init_directives: bool = False,
    drops: Optional[dict] = None,
) -> list[Example]:
    out: list[Example] = []
    reasons: Counter = Counter()
    checked = False
    for row in rows:
        if not checked:  # fail fast on a misnamed column instead of dropping every row
            fields = [("text_field", spec.text_field), ("code_field", spec.code_field)]
            for name in ("type_field", "graph_field", "renamed_code_field"):
                if getattr(spec, name):
                    fields.append((name, getattr(spec, name)))
            for name, col in fields:
                if col not in row:
                    raise KeyError(f"{spec.name}: {name} {col!r} not found; columns are {sorted(row)}")
            checked = True
        text = normalize_text(row.get(spec.text_field) or "")
        code = normalize_code(row.get(spec.code_field) or "", strip_init_directives)
        if not text:
            reasons["empty_text"] += 1
            continue
        if not code:
            reasons["empty_code"] += 1
            continue
        if spec.type_field:
            dtype = str(row.get(spec.type_field) or "").strip() or infer_diagram_type(code)
        else:
            dtype = infer_diagram_type(code)
        ex = Example(id=example_id(spec.name, text, code), text=text, code=code,
                     diagram_type=dtype, source=spec.name)
        if spec.graph_field:
            if not row.get(spec.graph_field):
                reasons["empty_graph"] += 1
                continue
            ex["graph"] = row[spec.graph_field]
        if spec.renamed_code_field:
            renamed = normalize_code(row.get(spec.renamed_code_field) or "", strip_init_directives)
            if not renamed:
                reasons["empty_code_renamed"] += 1
                continue
            ex["code_renamed"] = renamed
        out.append(ex)
    _record(drops, "build", reasons)
    return out


def filter_by_type(
    examples: list[Example],
    include_types: Optional[list[str]],
    exclude_types: list[str],
    drops: Optional[dict] = None,
) -> list[Example]:
    include = set(include_types) if include_types is not None else None
    exclude = set(exclude_types)
    out, reasons = [], Counter()
    for ex in examples:
        t = ex["diagram_type"]
        if (include is not None and t not in include) or t in exclude:
            reasons[t] += 1
        else:
            out.append(ex)
    _record(drops, "type_filter", reasons)
    return out


def dedupe(examples: list[Example], drops: Optional[dict] = None) -> list[Example]:
    """Drop exact (text, code) duplicates; the first occurrence wins."""
    seen, out = set(), []
    for ex in examples:
        key = (ex["text"], ex["code"])
        if key in seen:
            continue
        seen.add(key)
        out.append(ex)
    _record(drops, "dedupe", Counter({"duplicate": len(examples) - len(out)}))
    return out
