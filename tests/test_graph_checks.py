"""Checks for code that Mermaid reads differently from what the author meant (plan 004b),
and the v8 rules that fix it."""

import importlib.util
from pathlib import Path

import pytest

from deep_mermaid.graph.checks import check_row, lost_words
from deep_mermaid.graph.extract import ExtractResult
from deep_mermaid.graph.schema import Entity, Graph, Relation

ROOT = Path(__file__).resolve().parents[1]
# Loaded by path under its own name: a plain `import fix` / `import build` would shadow
# scripts/expand_dataset/build.py for test_expand_dataset.py.
_spec = importlib.util.spec_from_file_location("fix_data_v8", ROOT / "scripts" / "fix_data_v8" / "fix.py")
_fix = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_fix)
fix_class_capital, fix_class_generic, fix_class_multiword = _fix.fix_class_capital, _fix.fix_class_generic, _fix.fix_class_multiword
fix_class_stray_end, fix_state_multiword = _fix.fix_class_stray_end, _fix.fix_state_multiword
fix_state_pipe, fix_state_semicolon = _fix.fix_state_pipe, _fix.fix_state_semicolon

from tests.test_graph_extract import needs_node  # noqa: E402


def no_graph_issues(code, dtype):
    """The code-only checks: check_row with an empty stand-in graph, minus lost_words (which the
    empty graph would trigger; it has its own test below)."""
    return [x for x in check_row(code, dtype, ExtractResult(Graph(dtype))) if x != "lost_words"]


# --- code-only checks ------------------------------------------------------------------

@pytest.mark.parametrize("code,dtype,issue", [
    ("stateDiagram-v2\n  Idle --> Select Product : picked", "stateDiagram", "state_multiword_name"),
    ("stateDiagram-v2\n  [*] --> Green;", "stateDiagram", "state_semicolon"),
    ("stateDiagram-v2\n  Open -->|Resolved| Resolved", "stateDiagram", "state_pipe_label"),
    ("classDiagram\n  Class Member", "classDiagram", "class_capital_Class"),
    ("classDiagram\n  Librarian -- Manage Inventory", "classDiagram", "class_multiword_name"),
    ("classDiagram\n  class A {\n    +items: List<Item>\n  }", "classDiagram", "class_generic_angle"),
    ("classDiagram\n  class A\nend", "classDiagram", "class_stray_end"),
    ("graph TD\n  A[Protons] --> B[Nucleus]\n  A[Neutrons] --> B[Nucleus]", "flowchart", "flow_id_relabelled"),
])
def test_each_check_fires(code, dtype, issue):
    assert issue in no_graph_issues(code, dtype)


@pytest.mark.parametrize("code,dtype", [
    ("stateDiagram-v2\n  Idle --> Busy : Select Product\n  state \"Select Product\" as SP", "stateDiagram"),  # label, declaration
    ("classDiagram\n  class A {\n    <<interface>>\n    +items: List~Item~\n  }", "classDiagram"),
    ("graph TD\n  CEO-->Manager1[Manager 1];\n  Manager1-->Employee1[Employee 1];", "flowchart"),  # `-->` is not a `>` shape
    ("graph TD\n  A[Start] --> B[End]\n  A --> C[Other]", "flowchart"),  # ID reused without a new label
    ('graph TD\n  A["Call f(x)"] --> B["Call f(y)"]', "flowchart"),  # `f(x)` inside a quoted label
    ("graph TD\n  A -->|Yes (ok)| B\n  B -->|No (retry)| A", "flowchart"),  # edge labels
    ('graph TD\n  A([Start]) --> B\n  A(["Start"]) --> C', "flowchart"),  # compound shape, same label
    ("stateDiagram-v2\n  A --> B : wait; retry", "stateDiagram"),  # `;` inside a label
    ("classDiagram\n  class School {\n    Class homeroom\n  }", "classDiagram"),  # a member, not `Class X`
    ("classDiagram\n  A --> B : uses<br>cache", "classDiagram"),  # an HTML line break, not a generic
])
def test_valid_syntax_is_not_flagged(code, dtype):
    assert no_graph_issues(code, dtype) == []


def test_punct_duplicate_uses_the_graph():
    g = Graph("stateDiagram", entities=[Entity("state", "Shipped"), Entity("state", "Shipped;")])
    assert "punct_duplicate" in check_row("stateDiagram-v2", "stateDiagram", ExtractResult(g))


def test_lost_words_ignores_syntax_and_counted_drops():
    g = Graph("erDiagram", entities=[Entity("entity", "A"), Entity("entity", "B")], relations=[Relation(0, 1, "rel", "has")])
    code = "erDiagram\n  A ||--o{ B : has"
    assert lost_words(code, "erDiagram", ExtractResult(g)) == []  # `o{` is cardinality, not a word
    assert lost_words(code + "\n  A ||--o{ B : owns", "erDiagram", ExtractResult(g)) == ["owns"]
    counted = ExtractResult(g, dropped={"duplicate_relation": 1})  # the accepted one-relation-per-pair limit
    assert lost_words(code + "\n  A ||--o{ B : owns", "erDiagram", counted) == []


# --- fix rules ---------------------------------------------------------------------------

def test_fix_state_multiword_declares_once_before_first_use():
    out = fix_state_multiword("stateDiagram-v2\n  [*] --> Idle\n  Idle --> Select Product : picked\n"
                              "  Select Product --> Idle")
    assert out.split("\n") == ["stateDiagram-v2", "  [*] --> Idle", '  state "Select Product" as SelectProduct',
                               "  Idle --> SelectProduct : picked", "  SelectProduct --> Idle"]


def test_fix_state_multiword_avoids_taken_ids():
    out = fix_state_multiword("stateDiagram-v2\n  SelectProduct --> Select Product")
    assert 'state "Select Product" as SelectProduct2' in out and "SelectProduct --> SelectProduct2" in out


def test_fix_state_semicolon_and_one_line_diagram():
    assert fix_state_semicolon("stateDiagram-v2\n  [*] --> Green;\n  Green --> Red;") == \
        "stateDiagram-v2\n  [*] --> Green\n  Green --> Red"
    assert fix_state_semicolon("stateDiagram-v2 [*] --> A; A --> [*]") == "stateDiagram-v2\n  [*] --> A\n  A --> [*]"


def test_fix_state_pipe():
    assert fix_state_pipe("  Open -->|Resolved| Resolved\n  A -->|| B") == "  Open --> Resolved : Resolved\n  A --> B"
    with pytest.raises(ValueError):  # two labels for one edge: no safe fix, the row is dropped
        fix_state_pipe("  A -->|Approve| B : done")


def test_fix_state_semicolon_keeps_labels():
    assert fix_state_semicolon("stateDiagram-v2\n  A --> B : wait; retry\n  B --> C: Timer Expires;") == \
        "stateDiagram-v2\n  A --> B : wait; retry\n  B --> C : Timer Expires"


def test_fix_class_rules():
    assert fix_class_capital("classDiagram\n  Class Member\n  class Book") == "classDiagram\n  class Member\n  class Book"
    body = "classDiagram\n  class School {\n    Class homeroom\n  }"
    assert fix_class_capital(body) == body
    assert fix_class_multiword("  Customer <|-- Inventory System\n  Inventory System : Update Stock") == \
        "  Customer <|-- InventorySystem\n  InventorySystem : Update Stock"
    assert fix_class_generic("  +m: Map<String, List<Bid>>\n  <<interface>>") == "  +m: Map~String, List~Bid~~\n  <<interface>>"
    assert fix_class_stray_end("classDiagram\n  class A\nend") == "classDiagram\n  class A"


@needs_node
def test_fixed_code_passes_every_check():
    from deep_mermaid.graph import extract_graphs
    code = fix_state_multiword("stateDiagram-v2\n  [*] --> Idle\n  Idle --> Select Product : picked\n  Select Product --> Idle")
    r = extract_graphs([code])[0]
    assert "Select Product" in {e.label for e in r.graph.entities}
    assert check_row(code, "stateDiagram", r) == []
    code = fix_class_generic("classDiagram\n  class Cart {\n    +items: List<Item>\n  }")
    r = extract_graphs([code])[0]
    assert "List~Item~" in r.graph.entities[0].attrs["members"] and check_row(code, "classDiagram", r) == []
