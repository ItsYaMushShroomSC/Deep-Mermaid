import json
from pathlib import Path

import pytest

from deep_mermaid.eval.mermaid_validity import ValidatorError, check_validator
from deep_mermaid.graph.extract import (
    decode_label, extract_graphs, from_raw_class, from_raw_er, from_raw_flowchart, from_raw_gantt,
    from_raw_mindmap, from_raw_sequence, from_raw_state, run_extractor, split_task_data,
)

SNAPSHOT = Path(__file__).parent / "fixtures" / "graph_raw_snapshot.json"


def _node_missing():
    try:
        check_validator()
    except ValidatorError as e:
        return str(e)
    return None


needs_node = pytest.mark.skipif(_node_missing() is not None, reason=f"validator unavailable: {_node_missing()}")


def _v(id, text=None, type=None):
    return {"id": id, "text": id if text is None else text, "type": type, "labelType": "text"}


def _e(start, end, type="arrow_point", stroke="normal", text="", length=1):
    return {"start": start, "end": end, "type": type, "stroke": stroke, "length": length, "text": text}


# --- mapping tables (pure Python, hand-written raw dumps) -------------------------

def test_flowchart_mapping():
    raw = {
        "direction": "LR",
        "vertices": [_v("A", "Start", "square"), _v("B", "Disk", "cyl"), _v("C"), _v("D", "Flag", "odd"),
                     _v("Outer")],  # a subgraph used as an edge endpoint is also listed as a vertex
        "edges": [_e("A", "B", text="yes"), _e("A", "B", text="again"), _e("A", "A"),
                  _e("B", "C", "double_arrow_circle", "dotted"), _e("C", "D", "arrow_open", "thick", length=2),
                  _e("Outer", "A")],
        "subgraphs": [{"id": "Inner", "title": "In", "nodes": ["C"]},
                      {"id": "Outer", "title": "Out", "nodes": ["Inner", "D"]}],
    }
    g, dropped = from_raw_flowchart(raw)
    assert [(e.kind, e.label, e.attrs.get("shape")) for e in g.entities] == [
        ("node", "Start", "rect"), ("node", "Disk", "cylinder"), ("node", "C", "rect"),
        ("node", "Flag", "asymmetric"), ("subgraph", "Out", None), ("subgraph", "In", None)]
    rels = {(g.entities[r.src].id, g.entities[r.tgt].id): r for r in g.relations}
    assert rels[("A", "B")].label == "yes"  # first of the duplicates kept
    assert ("A", "A") in rels  # self-loop kept
    assert rels[("B", "C")].kind == "dotted" and rels[("B", "C")].attrs == {"head": "circle", "both_ends": True}
    assert rels[("C", "D")].kind == "thick" and rels[("C", "D")].attrs["head"] == "open"
    assert rels[("Outer", "Inner")].kind == "contains" and rels[("Inner", "C")].kind == "contains"
    assert ("Outer", "C") not in rels  # only direct children
    assert g.attrs == {"direction": "LR"}
    assert dropped == {"duplicate_relation": 1, "edge_length": 1}


def test_decode_label():
    assert decode_label("say ﬂ°quot¶ßhiﬂ°quot¶ß &amp; go") == 'say #quot;hi#quot; & go'
    assert decode_label("ﬂ°°35¶ß1") == "#35;1"


def test_state_mapping():
    rel = lambda a, b, d="", s1=None, s2=None: {  # noqa: E731
        "stmt": "relation", "description": d,
        "state1": {"stmt": "state", "id": a, **({} if s1 is None else {"start": s1})},
        "state2": {"stmt": "state", "id": b, **({} if s2 is None else {"start": s2})}}
    raw = {"direction": "TB", "root": {"id": "root", "doc": [
        rel("root_start", "Idle", s1=True),
        {"stmt": "state", "id": "W", "type": "default", "description": "Waiting"},
        rel("Idle", "W", "go"), rel("Idle", "W", "again"),
        {"stmt": "state", "id": "ch", "type": "choice"},
        {"stmt": "state", "id": "Idle", "note": {"position": "right of", "text": "n"}},
        {"stmt": "state", "id": "C", "type": "default", "doc": [
            rel("C_start", "In", s1=True),
            {"stmt": "state", "id": "id-k3j2h1-1", "type": "divider", "doc": [rel("In", "Out")]},
        ]},
        {"stmt": "dir", "value": "LR"},
    ]}}
    g, dropped = from_raw_state(raw)
    by_id = {e.id: e for e in g.entities}
    assert by_id["root_start"].kind == "start" and by_id["C_start"].kind == "start"
    assert by_id["W"].label == "Waiting" and by_id["Idle"].label == "Idle"
    assert by_id["ch"].attrs == {"shape": "choice"} and by_id["ch"].label == ""
    assert by_id["C"].kind == "composite"
    assert not any("id-" in e.id for e in g.entities)  # random divider IDs never reach the graph
    contains = {(g.entities[r.src].id, g.entities[r.tgt].id) for r in g.relations if r.kind == "contains"}
    assert contains == {("C", "C_start"), ("C", "In"), ("C", "C/region1"), ("C/region1", "Out")}
    assert by_id["C/region1"].kind == "region"
    assert g.attrs == {"direction": "LR"}
    assert dropped == {"duplicate_relation": 1}


def test_state_bare_shape_syntax_and_region_starts():
    raw = {"direction": "TB", "root": {"id": "root", "doc": [
        {"stmt": "state", "id": "D", "type": "default"},
        {"stmt": "state", "id": "<<choice>>", "type": "default"},  # from `D <<choice>>` without `state`
        {"stmt": "state", "id": "C", "type": "default", "doc": [
            {"stmt": "state", "id": "id-x7q-1", "type": "divider", "doc": [
                {"stmt": "relation", "state1": {"stmt": "state", "id": "id-x7q-1_start", "start": True},
                 "state2": {"stmt": "state", "id": "X"}}]}]},
    ]}}
    g, dropped = from_raw_state(raw)
    by_id = {e.id: e for e in g.entities}
    assert "<<choice>>" not in by_id and by_id["D"].attrs["shape"] == "choice"
    assert by_id["C/region1_start"].kind == "start"  # deterministic, not the random divider ID
    assert dropped == {"bare_shape_syntax": 1}


def test_mindmap_mapping():
    node = lambda id, d, t, kids=(): {"nodeId": id, "descr": d, "type": t, "icon": None, "class": None,  # noqa: E731
                                     "children": list(kids)}
    raw = {"root": node("root", "Topic", 3, [node("a", "A", 2, [node("x", "x", 0)]), node("b", "B", 4)])}
    g, _ = from_raw_mindmap(raw)
    assert [(e.label, e.attrs["shape"]) for e in g.entities] == [
        ("Topic", "circle"), ("A", "square"), ("x", "default"), ("B", "cloud")]
    assert [(r.src, r.tgt, r.kind) for r in g.relations] == [(0, 1, "child"), (1, 2, "child"), (0, 3, "child")]


def _rels(g, kind=None):
    return {(g.entities[r.src].id, g.entities[r.tgt].id, r.kind) for r in g.relations if kind in (None, r.kind)}


def test_sequence_mapping():
    msg = lambda f, t, ty, text="": {"from": f, "to": t, "type": ty, "message": text}  # noqa: E731
    raw = {"actors": [{"name": "A", "description": "Alice", "type": "participant"},
                      {"name": "B", "description": "B", "type": "actor"}],
           "messages": [msg("A", "B", 0, "hi"), msg(None, None, 12, "ok"), msg("B", "A", 1, "yes"),
                        msg(None, None, 13, "bad"), msg("A", "A", 3, "think"), msg(None, None, 14),
                        msg("A", None, 17), msg("A", "B", 2, "a note"), msg(None, None, 26)],
           "boxes": 0, "created": 0, "destroyed": 0}
    g, dropped = from_raw_sequence(raw)
    kinds = [(e.kind, e.label, e.attrs) for e in g.entities]
    assert kinds[:2] == [("participant", "Alice", {}), ("actor", "B", {})]
    msgs = [e for e in g.entities if e.kind == "message"]
    assert [(m.label, m.attrs["arrow"]) for m in msgs] == [("hi", "solid"), ("yes", "dotted"), ("think", "solid_cross")]
    blocks = {e.attrs["block_type"]: e.id for e in g.entities if e.kind == "block"}
    assert set(blocks) == {"alt", "else"}
    assert (blocks["alt"], blocks["else"], "contains") in _rels(g)  # the else section is a block inside alt
    by_label = {e.label: e.id for e in msgs}
    assert (blocks["alt"], by_label["yes"], "contains") in _rels(g)
    assert (blocks["else"], by_label["think"], "contains") in _rels(g)
    assert (by_label["think"], "A", "self") in _rels(g)  # one relation for a self-message
    assert ("A", "B", "order") in _rels(g)
    assert len(_rels(g, "next")) == 2  # hi -> yes -> think
    assert g.attrs == {"autonumber": True}
    assert dropped == {}  # notes and activations are counted by strip_styling


def test_class_mapping_normalizes_direction():
    cls = lambda i: {"id": i, "label": i, "type": "", "annotations": [], "members": [], "methods": []}  # noqa: E731
    rel = lambda a, b, t1, t2, line=0, c1="none", c2="none", title="": {  # noqa: E731
        "id1": a, "id2": b, "type1": t1, "type2": t2, "lineType": line, "title1": c1, "title2": c2, "title": title}
    animal = cls("Animal") | {"annotations": ["interface"],
                              "members": [{"visibility": "+", "id": "String name", "classifier": ""}],
                              "methods": [{"visibility": "+", "id": "eat", "parameters": "food",
                                           "returnType": "void", "classifier": "$"}]}
    raw = {"direction": "TB", "classes": [animal, cls("Dog"), cls("Cat"), cls("Leg"), cls("Food")],
           "relations": [rel("Animal", "Dog", 1, "none"), rel("Cat", "Animal", "none", 1),
                         rel("Dog", "Leg", "none", 3, c1="1", c2="*", title="has"),
                         rel("Leg", "Food", 3, "none", line=1, c1="many", c2="1")],
           "notes": 0, "namespaces": 0}
    g, _ = from_raw_class(raw)
    by_id = {e.id: e for e in g.entities}
    assert by_id["Animal"].attrs == {"annotation": "interface", "members": "+String name\n+eat(food)$ void"}
    rels = {(g.entities[r.src].id, g.entities[r.tgt].id): r for r in g.relations}
    assert rels[("Dog", "Animal")].kind == rels[("Cat", "Animal")].kind == "inheritance"  # `A <|-- B` == `B --|> A`
    assert rels[("Dog", "Leg")].attrs == {"card_src": "1", "card_tgt": "*"} and rels[("Dog", "Leg")].label == "has"
    # `Leg "many" <.. "1" Food`: marker at Leg, so Food -> Leg, cardinalities follow their ends
    assert rels[("Food", "Leg")].kind == "dependency" and rels[("Food", "Leg")].attrs == {"card_src": "1", "card_tgt": "many"}


def test_er_mapping_swaps_cardinalities():
    ent = lambda n, i, attrs=(): {"name": n, "id": i, "label": n, "alias": "", "attributes": list(attrs)}  # noqa: E731
    raw = {"direction": "TB",
           "entities": [ent("CUSTOMER", "e-C", [{"type": "string", "name": "name", "keys": ["PK", "FK"],
                                                 "comment": "the name"}]), ent("ORDER", "e-O")],
           # `CUSTOMER |o--o{ ORDER`: Mermaid's cardA is the symbol next to ORDER
           "relationships": [{"a": "e-C", "b": "e-O", "role": "places", "cardA": "ZERO_OR_MORE",
                              "cardB": "ZERO_OR_ONE", "relType": "NON_IDENTIFYING"}]}
    g, _ = from_raw_er(raw)
    assert g.entities[0].attrs == {"attributes": 'string name PK,FK "the name"'}
    [r] = g.relations
    assert (r.src, r.tgt, r.label) == (0, 1, "places")
    assert r.attrs == {"card_src": "zero_or_one", "card_tgt": "zero_or_more", "identifying": False}


def test_split_task_data():
    assert split_task_data(":done, crit, t1, 2024-01-01, 3d") == {
        "tags": ["done", "crit"], "id": "t1", "start": "2024-01-01", "end": "3d", "after": []}
    assert split_task_data(":after a b, 2d") == {"tags": [], "id": None, "start": None, "end": "2d", "after": ["a", "b"]}
    assert split_task_data(":active, 0, 30") == {"tags": ["active"], "id": None, "start": "0", "end": "30", "after": []}
    assert split_task_data(":3d")["end"] == "3d"


def test_gantt_mapping():
    task = lambda d, data, s: {"descr": d + " ", "data": data, "section": s}  # noqa: E731
    raw = {"title": "Plan", "dateFormat": "YYYY-MM-DD", "excludes": ["weekends"],
           "tasks": [task("Kickoff", ":milestone, k1, 2024-01-01, 0d", None), task("One", ":done, t1, 2024-01-02, 3d", "A"),
                     task("Two", ":after t1 k1, 2d", "A"), task("Three", ":t3, after nope, 1d", "B")]}
    g, dropped = from_raw_gantt(raw)
    by_label = {e.label: e for e in g.entities}
    assert by_label["Kickoff"].attrs == {"timing": "2024-01-01, 0d", "done": False, "active": False, "crit": False,
                                         "milestone": True}
    assert by_label["Two"].attrs["timing"] == "2d"  # `after` moved into relations
    assert by_label["Three"].attrs["timing"] == "after nope, 1d"  # unknown `after` stays as text
    after ={(g.entities[r.src].label, g.entities[r.tgt].label) for r in g.relations if r.kind == "after"}
    assert after == {("Two", "One"), ("Two", "Kickoff")}
    nxt = [(g.entities[r.src].label, g.entities[r.tgt].label) for r in g.relations if r.kind == "next"]
    assert nxt == [("Kickoff", "One"), ("One", "Two"), ("Two", "Three")]
    contains = {(g.entities[r.src].label, g.entities[r.tgt].label) for r in g.relations if r.kind == "contains"}
    assert contains == {("A", "One"), ("A", "Two"), ("B", "Three")}  # Kickoff is before any section
    assert g.attrs == {"title": "Plan", "dateFormat": "YYYY-MM-DD", "excludes": "weekends"}
    assert dropped == {"unknown_after": 1}


# --- Node ---------------------------------------------------------------------------

@needs_node
def test_mermaid_db_api_unchanged():
    """Fails if a Mermaid upgrade changes the internal db that extract.mjs reads (decision 15)."""
    snap = json.loads(SNAPSHOT.read_text(encoding="utf-8"))
    outs = run_extractor([s["code"] for s in snap.values()])
    for (name, s), out in zip(snap.items(), outs):
        assert out["type"] == s["type"], name
        assert out["raw"] == s["raw"], f"{name}: Mermaid's parsed output changed; check extract.py's mapping"


@needs_node
def test_batch_order_errors_and_unsupported_types():
    codes = ["flowchart TD\n  A --> B", "flowchart TD\n  A -->", 'pie\n  "a" : 1', "",
             "mindmap\n  root\n    child"]
    res = extract_graphs(codes)
    assert [r.graph is not None for r in res] == [True, False, False, False, True]
    assert res[2].error == "unsupported:pie"
    assert res[3].error == "empty diagram"
    assert [e.label for e in res[4].graph.entities] == ["root", "child"]


@needs_node
def test_extract_counts_styling():
    [r] = extract_graphs(["flowchart TD\n  A --> B\n  A --> B\n  classDef x fill:#f00\n  B:::x"])
    assert r.dropped == {"duplicate_relation": 1, "classDef": 1, "class": 1}
