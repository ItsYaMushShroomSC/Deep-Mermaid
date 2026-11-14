import pytest

from deep_mermaid.data.diagram_types import CANONICAL_TYPES, infer_diagram_type


@pytest.mark.parametrize("keyword, expected", sorted(CANONICAL_TYPES.items()))
def test_every_keyword(keyword, expected):
    assert infer_diagram_type(f"{keyword}\n  A --> B") == expected


@pytest.mark.parametrize("code, expected", [
    ("graph TD\n  A-->B", "flowchart"),
    ("graph TD;\n  A-->B;", "flowchart"),
    ("sequenceDiagram;participant A", "sequenceDiagram"),                   # one-liner with ';'
    ("graph TD;A-->B;B-->C", "flowchart"),
    ("flowchart LR\n  A-->B", "flowchart"),
    ("sequenceDiagram;\n  A->>B: hi", "sequenceDiagram"),
    ("classDiagram;\n  class A", "classDiagram"),
    ("stateDiagram-v2\n  [*] --> A", "stateDiagram"),
    ("stateDiagram\n  [*] --> A", "stateDiagram"),
    ("erDiagram;\n  A ||--o{ B : has", "erDiagram"),
    ("   \n\n  gantt\n  title X", "gantt"),                                  # leading blank/indent
    ("%% a comment\n%% another\nmindmap\n  root", "mindmap"),               # %% comments
    ("%%{init: {'theme': 'dark'}}%%\nsequenceDiagram\n  A->>B: x", "sequenceDiagram"),
    ("%%{init: {\n  'theme': 'dark'\n}}%%\ngraph TD\n  A-->B", "flowchart"),  # multi-line init
    ("---\ntitle: Demo\n---\nflowchart TD\n  A-->B", "flowchart"),         # front matter
    ("```mermaid\ngraph TD\n  A-->B\n```", "flowchart"),                     # fenced
    ("```\nerDiagram\n```", "erDiagram"),
    ("usecase\n  actor User", "other:usecase"),
    ("componentDiagram\n  x", "other:componentDiagram"),
    ("", "other:empty"),
    ("   \n%% only a comment\n", "other:empty"),
])
def test_infer(code, expected):
    assert infer_diagram_type(code) == expected
