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
SEQUENCES = [
    "sequenceDiagram\n  participant A as Alice\n  actor B\n  A->>B: solid\n  B-->>A: dotted\n  A->B: open\n"
    "  A-->B: dotted open\n  A-xB: cross\n  A--xB: dotted cross\n  A-)B: async\n  A--)B: dotted async\n"
    "  A<<->>B: both\n  A<<-->>B: both dotted\n  A->>A: self",
    "sequenceDiagram\n  autonumber\n  A->>B: start\n  loop every minute\n    B-->>A: ping\n    alt ok\n      A->>B: yes\n"
    "    else bad\n      A->>B: no\n    else worse\n      A->>B: abort\n    end\n  end\n  par one\n    A->>B: p1\n"
    "  and two\n    B->>A: p2\n  end\n  critical c\n    A->>B: c1\n  option fallback\n    A->>B: c2\n  end\n"
    "  opt maybe\n    A->>B: o\n  end\n  break stop\n    A->>B: b\n  end\n  rect rgb(200, 200, 255)\n    A->>B: r\n  end",
    # labels that read as keywords must be written as aliases
    "sequenceDiagram\n  participant P as Participant\n  participant L as Loop\n  P->>L: keyword names",
]
CLASSES = [
    "classDiagram\n  class Animal {\n    <<interface>>\n    +String name\n    -int age$\n    +eat(food) void\n"
    "    +sleep()*\n    #List~int~ ids\n  }\n  Animal <|-- Dog\n  Cat --|> Animal\n  Dog \"1\" --> \"*\" Leg : has\n"
    "  Dog ..> Food\n  Dog *-- Tail\n  Owner o-- Dog\n  Dog -- Collar\n  Dog .. Toy\n  Shape ..|> Drawable\n  Node --> Node : next",
    "classDiagram\n  direction LR\n  class Empty\n  A <-- B\n  C --* D\n  E --o F",
]
ERS = [
    'erDiagram\n  CUSTOMER ||--o{ ORDER : places\n  ORDER }|..|{ ITEM : "contains many"\n  CUSTOMER |o--|| ADDRESS : ""\n'
    '  EMPLOYEE }o--|| EMPLOYEE : "reports to"\n  CUSTOMER {\n    string name PK "the name"\n    int id PK,FK\n  }\n  LONELY',
    'erDiagram\n  STUDENT ||--o{ "CLASS" : enrolls\n  "CLASS" ||--o{ ASSIGNMENT : has',
]
GANTTS = [
    "gantt\n  title Plan\n  dateFormat YYYY-MM-DD\n  excludes weekends\n  Kickoff :milestone, k1, 2024-01-01, 0d\n"
    "  section A\n  Task one :done, t1, 2024-01-01, 3d\n  Task two :after t1, 2d\n  section B\n"
    "  Task three :crit, t3, after t1 k1, 1w\n  Task four :active, after t3, 2d",
    "gantt\n  section Lights\n  Green :active, 0, 30\n  Yellow :active, 30, 35",  # getTasks() throws on this
    "gantt\n  section Sales\n  Electronics : 20, 15, 30, 25, 35\n  Broken :b1, after missing, 2d\n  Next :after b1, 1d",
]
MINDMAPS = [
    "mindmap\n  root((Topic))\n    A[Branch]\n      a1\n      a2\n    B(Round)\n      b1))Bang((\n"
    "    C)Cloud(\n      c1{{Hex}}",
    'mindmap\n  Plain root\n    ["Label (with) brackets"]\n    Child two\n      Grandchild',
]


@needs_node
def test_render_is_valid_and_round_trips():
    codes = FLOWCHARTS + STATES + MINDMAPS + SEQUENCES + CLASSES + ERS + GANTTS  # one batch: Node calls cost seconds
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


@pytest.mark.parametrize("graph", [
    # state: two composites that contain each other, plus a self-containing state
    Graph("stateDiagram", entities=[Entity("composite", "A"), Entity("composite", "B"), Entity("state", "C"),
                                    Entity("state", "D")],
          relations=[Relation(0, 1, "contains"), Relation(1, 0, "contains"), Relation(3, 3, "contains"),
                     Relation(2, 3, "transition"), Relation(1, 2, "contains")]),
    # sequence: two blocks that contain each other, and a message inside them
    Graph("sequenceDiagram", entities=[Entity("participant", "P"), Entity("block", "x", {"block_type": "loop"}),
                                       Entity("block", "y", {"block_type": "opt"}), Entity("message", "hi")],
          relations=[Relation(1, 2, "contains"), Relation(2, 1, "contains"), Relation(2, 3, "contains"),
                     Relation(3, 0, "from"), Relation(3, 0, "to")]),
])
def test_render_survives_containment_cycles(graph):
    """A predicted graph can contain itself; rendering must still finish (it used to loop until out of memory)."""
    assert isinstance(render(graph), str)
