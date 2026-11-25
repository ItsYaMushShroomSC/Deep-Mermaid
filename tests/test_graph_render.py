import pytest

from deep_mermaid.eval.mermaid_validity import ValidatorError, check_validator, validate_mermaid
from deep_mermaid.graph.extract import extract_graphs
from deep_mermaid.graph.render import FLOW_BRACKETS, MINDMAP_BRACKETS, _flow_link, render
from deep_mermaid.graph.schema import Entity, Graph, Relation, graphs_equal
from deep_mermaid.graph.vocab import OTHER, apply_vocab, build_vocab


def _node_missing():
    try:
        check_validator()
    except ValidatorError as e:
        return str(e)
    return None


needs_node = pytest.mark.skipif(_node_missing() is not None, reason=f"validator unavailable: {_node_missing()}")

FLOWCHARTS = [
    "flowchart TD\n  A[Start] --> B{Ok?}\n  B -->|yes| C[Done]\n  B -->|no| A",
    "graph LR\n  A --> B --> C\n  A & B --> D",
    "flowchart TD\n  " + "\n  ".join(f"N{i}{o}x{i}{c}" for i, (o, c) in enumerate([
        ("[", "]"), ("(", ")"), ("([", "])"), ("[[", "]]"), ("[(", ")]"), ("((", "))"), ("(((", ")))"),
        (">", "]"), ("{", "}"), ("{{", "}}"), ("[/", "/]"), ("[\\", "\\]"), ("[/", "\\]"), ("[\\", "/]")])),
    "flowchart LR\n  A --- B\n  B -.- C\n  C === D\n  D -.-> E\n  E ==> F\n  F --o G\n  G --x H\n  H ~~~ I",
    "flowchart LR\n  A <--> B\n  B o--o C\n  C x--x D\n  D <-.-> E\n  E <==> F",
    "flowchart TD\n  A -->|loop| A\n  A -- text with A in it --> B",
    "flowchart TB\n  subgraph Outer[Big box]\n    subgraph Inner\n      C\n    end\n    D\n  end\n  Outer --> E\n  C --> D",
    'flowchart LR\n  A["say #quot;hi#quot; & (go)"] --> B["line<br/>break"]\n  B --> C@{ shape: doc, label: "Doc" }',
]
STATES = [
    "stateDiagram-v2\n  [*] --> Idle\n  Idle --> Busy : start\n  Busy --> Idle : done\n  Busy --> [*]",
    'stateDiagram-v2\n  state "Waiting for input" as W\n  [*] --> W\n  W --> W : tick\n  W : second line',
    "stateDiagram-v2\n  direction LR\n  state ch <<choice>>\n  state f <<fork>>\n  state j <<join>>\n"
    "  [*] --> f\n  f --> A\n  f --> B\n  A --> j\n  B --> j\n  j --> ch\n  ch --> [*] : ok\n  ch --> A : retry",
    "stateDiagram-v2\n  [*] --> Outer\n  state Outer {\n    [*] --> Mid\n    state Mid {\n      [*] --> Deep\n"
    "      Deep --> [*]\n    }\n    Mid --> Leaf\n  }\n  Leaf --> Done\n  Deep --> Done\n  Done --> [*]",
    "stateDiagram\n  [*] --> A\n  A --> B\n  B --> A",
    # concurrency regions, each with its own [*]; a state declared in region 1 but used in region 2
    "stateDiagram-v2\n  [*] --> Bid\n  state Bid {\n    state \"Clock\" as C\n    [*] --> Intake\n    Intake --> [*]\n"
    "    --\n    [*] --> C\n    C --> C : tick\n    C --> [*]\n  }\n  Bid --> [*]",
    # a state first mentioned inside one composite and used in another; `X <<choice>>` without `state`
    "stateDiagram-v2\n  state a {\n    [*] --> P\n    P --> Q\n  }\n  state b {\n    Q --> R\n  }\n"
    "  state c {\n    R --> [*]\n  }\n  R --> D\n  D <<choice>>\n  D --> [*]",
]
MINDMAPS = [
    "mindmap\n  root((Topic))\n    A[Branch]\n      a1\n      a2\n    B(Round)\n      b1))Bang((\n"
    "    C)Cloud(\n      c1{{Hex}}",
    'mindmap\n  Plain root\n    ["Label (with) brackets"]\n    Child two\n      Grandchild',
]


@needs_node
def test_render_is_valid_and_round_trips():
    codes = FLOWCHARTS + STATES + MINDMAPS  # one batch: each Node call costs a few seconds
    first = extract_graphs(codes)
    assert all(r.graph is not None for r in first), [(c, r.error) for c, r in zip(codes, first) if r.graph is None]
    outs = [render(r.graph) for r in first]
    problems = [f"invalid: {v.error}\n{o}" for o, v in zip(outs, validate_mermaid(outs)) if not v.valid]
    for r, o, second in zip(first, outs, extract_graphs(outs)):
        ok, diff = graphs_equal(r.graph, second.graph) if second.graph else (False, second.error)
        if not ok:
            problems.append(f"round-trip: {diff}\n{o}")
    assert not problems, "\n\n".join(problems)


def test_render_is_deterministic_and_order_independent():
    a = Graph("flowchart", {"direction": "TB"},
              [Entity("node", "B", {"shape": "rect"}), Entity("node", "A", {"shape": "diamond"})],
              [Relation(1, 0, "solid", "", {"head": "arrow", "both_ends": False})])
    b = Graph("flowchart", {"direction": "TB"}, list(reversed(a.entities)),
              [Relation(0, 1, "solid", "", {"head": "arrow", "both_ends": False})])
    assert render(a) == render(b) == 'flowchart TB\n    n0{"A"}\n    n1["B"]\n    n0 --> n1'


def test_flow_links():
    assert [_flow_link(k, "arrow", False) for k in ("solid", "dotted", "thick")] == ["-->", "-.->", "==>"]
    assert [_flow_link(k, "open", False) for k in ("solid", "dotted", "thick")] == ["---", "-.-", "==="]
    assert _flow_link("solid", "circle", True) == "o--o" and _flow_link("thick", "arrow", True) == "<==>"
    assert _flow_link("invisible", "open", False) == "~~~"
    assert _flow_link(OTHER, OTHER, False) == "---"


def test_other_renders_with_defaults():
    g = Graph("flowchart", {"direction": "TB"},
              [Entity("node", "A", {"shape": "doublecircle"}), Entity("node", "B", {"shape": "rect"})],
              [Relation(0, 1, "thick", "", {"head": "cross", "both_ends": False})])
    vocab = {"types": build_vocab([g] * 5 + [Graph("flowchart", {"direction": "TB"},
                                                   [Entity("node", "C", {"shape": "rect"})])] * 5)}
    vocab["types"]["flowchart"]["entity_attrs"]["shape"].pop("doublecircle", None)
    mapped = apply_vocab(g, vocab)
    assert mapped.entities[0].attrs["shape"] == OTHER
    assert 'n0["A"]' in render(mapped)  # `other` shape draws as a rectangle


def test_every_bracket_table_shape_is_named():
    assert set(FLOW_BRACKETS) >= {"rect", "round", "stadium", "subroutine", "cylinder", "circle", "doublecircle",
                                  "asymmetric", "diamond", "hexagon", "lean_right", "lean_left", "trapezoid",
                                  "inv_trapezoid"}
    assert set(MINDMAP_BRACKETS) == {"square", "round", "circle", "cloud", "bang", "hexagon"}
