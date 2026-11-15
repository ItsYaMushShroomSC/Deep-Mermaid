import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "clean_dataset"))
from rules import apply_rules  # noqa: E402

CASES = [
    # (broken, expected repair)
    ("classDiagram\n  Class Book {\n    +title\n  }", "classDiagram\n  class Book {\n    +title\n  }"),
    ("erDiagram;\n  A ||--o{ B : has;", "erDiagram\n  A ||--o{ B : has"),
    ("gantt;\n  title T;\n  section S;", "gantt\n  title T\n  section S"),
    ("erDiagram\n  USER ||--o{ POST", 'erDiagram\n  USER ||--o{ POST : ""'),
    ("erDiagram\n  P ||--o{ W : admitted to", 'erDiagram\n  P ||--o{ W : "admitted to"'),
    ("erDiagram\n  A ||--o{ B : logs", "erDiagram\n  A ||--o{ B : logs"),       # single word stays bare
    ('erDiagram\n  A ||--o{ B : " logs"', 'erDiagram\n  A ||--o{ B : "logs"'),  # no padding in quotes
    ("erDiagram\n  U {\n    List<Post> posts\n  }", "erDiagram\n  U {\n    List~Post~ posts\n  }"),
    ("graph TD;\n    A[Egg] --> B[Caterpillar (Larva)];", 'graph TD\n    A[Egg] --> B["Caterpillar (Larva)"]'),
    ("graph TD;\n    Client Devices --> Edge Servers;\n    Edge Servers --> Cache;",
     'graph TD\n    Client_Devices["Client Devices"] --> Edge_Servers["Edge Servers"]\n    Edge_Servers --> Cache'),
]


@pytest.mark.parametrize("broken,expected", CASES)
def test_apply_rules(broken, expected):
    assert apply_rules(broken) == expected


def test_untouched_types_and_shapes():
    seq = "sequenceDiagram\n  A->>B: hi;"
    assert apply_rules(seq) == seq                              # no fixer for sequence diagrams
    cyl = "flowchart TD\n  DB[(Database)] --> X([Stadium])"
    assert apply_rules(cyl) == cyl                              # cylinder/stadium shapes aren't quoted


@pytest.mark.node
def test_rule_fixes_parse():
    from deep_mermaid.eval.mermaid_validity import check_validator, validate_mermaid, ValidatorError
    try:
        check_validator()
    except ValidatorError as e:
        pytest.skip(str(e))
    broken = [b for b, e in CASES if b != e and '" ' not in b]   # inputs that should fail to parse
    assert not any(v.valid for v in validate_mermaid(broken))
    assert all(v.valid for v in validate_mermaid([apply_rules(b) for b, _ in CASES]))
