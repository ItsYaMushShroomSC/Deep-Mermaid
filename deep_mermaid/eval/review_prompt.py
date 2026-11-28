"""Prompt, rubric and output schema for the description review (structured PR 4c, plan 004 Part B).

Claude compares a dataset row's DESCRIPTION with its DIAGRAM, re-drawn from the gold graph
(`render(graph)`), so it sees what Mermaid parsed rather than what the code seems to say.
It flags mismatches; it never rewrites the code.

Bump REVIEW_VERSION on ANY change to the prompt or schema: it is part of the cache key.
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict

REVIEW_VERSION = "review-v1"

SYSTEM_PROMPT = """\
You check a text-to-diagram dataset for rows whose diagram does not match its description. \
For each row you get the DESCRIPTION someone wrote and the DIAGRAM stored for it, as Mermaid code.

The diagram was re-drawn from what Mermaid's parser understood, so:
- Hidden IDs may be renamed to n0, n1, ...; styling, colours, notes and comments are removed; \
entities may be listed in a different order. None of these are issues.
- Read the diagram literally. If a name looks split, merged or misplaced, that is how the \
dataset stores it, and it can be an issue.

The diagram type is fixed by the dataset and may differ from the kind of diagram the \
description names (for example a "component diagram" or "use case diagram" drawn as a \
flowchart or class diagram). Do not flag the type itself; judge whether the content fits.

Decide whether the diagram fulfils the description:
- "yes": everything the description explicitly asks for is there (wording may differ), and \
nothing contradicts it. Reasonable extra detail and reasonable interpretation of vague \
wording are fine.
- "minor": a small gap, but the diagram still does what was asked: one named element missing, \
one unrelated extra element, one wrong or garbled label, or one relation that is off.
- "major": the diagram does not do what was asked: a different topic, several named elements \
missing, structure that contradicts the description (wrong order, wrong branching, wrong \
direction of a key relationship), or text so garbled that the meaning changes.

List each issue you find, then give the verdict. Be concrete and short. When unsure between \
two levels, choose the milder one. Do not flag style, layout or Mermaid syntax.
"""


def build_user_prompt(description: str, diagram_type: str, diagram: str) -> str:
    return f"DESCRIPTION:\n{description}\n\nDIAGRAM TYPE: {diagram_type}\n\nDIAGRAM:\n{diagram}\n"


class ReviewIssue(BaseModel):
    model_config = ConfigDict(extra="forbid")

    kind: Literal["missing", "extra", "wrong"]
    what: str


class ReviewResult(BaseModel):
    """Validated review output."""

    model_config = ConfigDict(extra="forbid")

    issues: list[ReviewIssue]
    match: Literal["yes", "minor", "major"]


# Hand-written so it uses only plain types, enums, required fields and additionalProperties=false.
# `issues` comes first so the model lists problems before committing to a verdict.
OUTPUT_SCHEMA: dict = {
    "type": "object",
    "properties": {
        "issues": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "kind": {"type": "string", "enum": ["missing", "extra", "wrong"]},
                    "what": {"type": "string", "description": "One short sentence."},
                },
                "required": ["kind", "what"],
                "additionalProperties": False,
            },
        },
        "match": {"type": "string", "enum": ["yes", "minor", "major"]},
    },
    "required": ["issues", "match"],
    "additionalProperties": False,
}
