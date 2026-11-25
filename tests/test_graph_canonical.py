import re

import pytest

from deep_mermaid.eval.mermaid_validity import ValidatorError, check_validator
from deep_mermaid.graph.canonical import canonical_order, canonicalize, canonicalize_ids
from deep_mermaid.graph.extract import extract_graphs, strip_styling
from deep_mermaid.graph.schema import Entity, Graph, Relation


def _node_missing():
    try:
        check_validator()
    except ValidatorError as e:
        return str(e)
    return None


needs_node = pytest.mark.skipif(_node_missing() is not None, reason=f"validator unavailable: {_node_missing()}")


def _g(labels, edges):
    return Graph("flowchart", {}, [Entity("node", x, {"shape": "rect"}, x) for x in labels],
                 [Relation(s, t, "solid") for s, t in edges])


def _labels(g, order):
    return [g.entities[i].label for i in order]


# --- canonical order (pure) ---------------------------------------------------

def test_bfs_from_root_children_by_label():
    g = _g(["C", "Root", "B", "A"], [(1, 0), (1, 2), (2, 3)])
    assert _labels(g, canonical_order(g)) == ["Root", "B", "C", "A"]


def test_pure_cycle_restarts_at_smallest_label():
    g = _g(["Y", "X", "Z"], [(0, 1), (1, 2), (2, 0)])
    assert _labels(g, canonical_order(g)) == ["X", "Z", "Y"]


def test_disconnected_parts_and_self_loops():
    g = _g(["B", "A", "D", "C"], [(0, 0), (0, 3), (2, 1)])  # B has a self-loop and is still a root
    assert _labels(g, canonical_order(g)) == ["B", "D", "C", "A"]


def test_duplicate_labels_are_deterministic_and_idempotent():
    g = _g(["Yes", "Q", "Yes", "Done"], [(1, 0), (1, 2), (2, 3)])
    once = canonicalize(g)
    assert [e.label for e in once.entities] == ["Q", "Yes", "Yes", "Done"]
    assert once.entities[2].id is not None and canonicalize(once) == once
    assert [(r.src, r.tgt) for r in once.relations] == [(0, 1), (0, 2), (2, 3)]  # the "Yes" with a child is second


# --- styling removal (pure) ---------------------------------------------------

def test_strip_styling_flowchart():
    code = ("flowchart TD\n  A[Start] --> B\n  classDef hot fill:#f00\n  class A,B hot\n  C:::hot --> A\n"
            "  style B fill:#0f0\n  linkStyle 0 stroke:#00f\n  click A \"https://x\"\n  %% comment")
    out, counts = strip_styling(code, "flowchart")
    assert out == "flowchart TD\n  A[Start] --> B\n  C --> A"
    assert counts == {"classDef": 1, "class": 2, "style": 1, "linkStyle": 1, "click": 1, "comment": 1}


def test_strip_styling_keeps_lookalike_nodes():
    code = "flowchart TD\n  classes --> style_guide\n  click_here --> B"
    assert strip_styling(code, "flowchart") == (code, {})


def test_strip_styling_state_notes_and_mindmap():
    state = ("stateDiagram-v2\n  A --> B\n  note right of A : one line\n  note left of B\n    two\n    lines\n"
             "  end note\n  B --> C")
    assert strip_styling(state, "stateDiagram") == ("stateDiagram-v2\n  A --> B\n  B --> C", {"note": 2})
    mm = "mindmap\n  root\n    A\n    ::icon(fa fa-book)\n    B\n    :::urgent large"
    assert strip_styling(mm, "mindmap") == ("mindmap\n  root\n    A\n    B", {"icon": 1, "class": 1})


# --- ID renaming (Node; one batch, since each Node call costs a few seconds) -----------

RENAME_CASES = {
    "labels": "flowchart TD\n  A[A is ready] -- go to B --> B\n  B -->|back to A| A\n  B --> C{C?}",
    "subgraphs": ("flowchart LR\n  subgraph My Group\n    X[Thing]\n  end\n  subgraph S2\n    Y[Other]\n  end\n"
                  "  X --> Y\n  classDef hot fill:#f00\n  Y:::hot"),
    "state": ('stateDiagram-v2\n  [*] --> Idle\n  state "Waiting long" as W\n  Idle --> W : wait for Idle\n'
              "  state ch <<choice>>\n  W --> ch\n  ch --> [*]"),
    "mindmap": 'mindmap\n  root((Topic))\n    A[Branch]\n      plain leaf\n    ["no id (here)"]',
    "cycle": "flowchart TD\n  Z[Last] --> A[First]\n  A --> M\n  M --> Z",
    "unsupported": "pie\n  \"a\" : 1",
    "invalid": "flowchart TD\n  A -->",
    "sequence": ("sequenceDiagram\n  participant A as Alice\n  participant Bob\n  A->>+Bob: hi A\n  Bob-->>-A: back\n"
                 "  activate A\n  deactivate A\n  Note over A,Bob: a note\n  A->>A: think"),
    "gantt": ("gantt\n  section A\n  First task :done, t1, 2024-01-01, 3d\n  t1 follow-up :after t1, 2d\n"
              "  Other :o2, after t1, 1d\n  axisFormat %d"),
    "class": "classDiagram\n  Animal <|-- Dog\n  note for Dog \"woof\"\n  class Dog:::hot",
}


@pytest.fixture(scope="module")
def renamed():
    return dict(zip(RENAME_CASES, canonicalize_ids(list(RENAME_CASES.values()))))


@needs_node
def test_rename_flowchart_never_touches_labels(renamed):
    r = renamed["labels"]
    assert r.ok, r.error
    assert r.code == ('flowchart TD\n  n0[A is ready] -- go to B --> n1["B"]\n'
                      "  n1 -->|back to A| n0\n  n1 --> n2{C?}")


@needs_node
def test_rename_flowchart_subgraphs_and_styling(renamed):
    r = renamed["subgraphs"]
    assert r.ok, r.error
    assert r.removed == {"classDef": 1, "class": 1}
    assert 'subgraph n0["My Group"]' in r.code and 'subgraph n1["S2"]' in r.code
    assert "classDef" not in r.code and ":::" not in r.code


@needs_node
def test_rename_state_hidden_ids_only(renamed):
    r = renamed["state"]
    assert r.ok, r.error
    assert "Idle --> n2 : wait for Idle" in r.code  # plain name kept, label untouched
    assert 'state "Waiting long" as n2' in r.code and "state n3 <<choice>>" in r.code


@needs_node
def test_rename_mindmap_keeps_default_shape_text(renamed):
    r = renamed["mindmap"]
    assert r.ok, r.error
    assert r.code == 'mindmap\n  n0((Topic))\n    n1[Branch]\n      plain leaf\n    n2["no id (here)"]'


@needs_node
def test_rename_failure_returns_original(renamed):
    for name in ("unsupported", "invalid"):
        assert not renamed[name].ok and renamed[name].code == RENAME_CASES[name]


@needs_node
def test_rename_sequence_aliases_and_strip_activations(renamed):
    r = renamed["sequence"]
    assert r.ok, r.error
    assert r.removed == {"activation": 4, "note": 1}
    alias = re.search(r"participant (n\d+) as Alice", r.code).group(1)
    assert "participant Bob" in r.code  # plain name kept
    assert f"{alias}->>Bob: hi A" in r.code and f"{alias}->>{alias}: think" in r.code  # message text untouched
    assert "activate" not in r.code and "Note" not in r.code and "->>+" not in r.code


@needs_node
def test_rename_gantt_ids_in_data_not_in_names(renamed):
    r = renamed["gantt"]
    assert r.ok, r.error
    assert "First task :done, n1, 2024-01-01, 3d" in r.code
    assert "t1 follow-up :after n1, 2d" in r.code  # the task name keeps "t1"
    assert re.search(r"Other :n\d+, after n1, 1d", r.code) and "axisFormat" not in r.code


@needs_node
def test_rename_class_keeps_names_and_strips_notes(renamed):
    r = renamed["class"]
    assert r.ok, r.error
    assert r.code == "classDiagram\n  Animal <|-- Dog\n  class Dog"


@needs_node
def test_renamed_graph_matches_original(renamed):
    r = renamed["cycle"]
    assert r.ok, r.error
    before, after = extract_graphs([RENAME_CASES["cycle"], r.code])
    assert [e.id for e in canonicalize(after.graph).entities] == ["n0", "n1", "n2"]
    assert [e.label for e in canonicalize(after.graph).entities] == [e.label for e in canonicalize(before.graph).entities]
