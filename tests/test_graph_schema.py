from deep_mermaid.graph.schema import Entity, Graph, Relation, graphs_equal, normalize_label


def _g(labels, rels, ids=None):
    ids = ids or [None] * len(labels)
    return Graph("flowchart", {"direction": "TB"},
                 [Entity("node", lbl, {"shape": "rect"}, i) for lbl, i in zip(labels, ids)],
                 [Relation(s, t, "solid", lbl, {"head": "arrow", "both_ends": False}) for s, t, lbl in rels])


def test_json_roundtrip():
    g = _g(["A", "B"], [(0, 1, "yes")], ids=["x", "y"])
    assert Graph.from_json(g.to_json()) == g


def test_normalize_label():
    assert normalize_label("  a\n  b ") == "a b"
    assert normalize_label("x<br/>y") == normalize_label("x<BR >y") == "x<br>y"
    assert normalize_label("a &amp; b") == "a & b"


def test_graphs_equal_ignores_ids_and_entity_order():
    a = _g(["Start", "End"], [(0, 1, "go")], ids=["A", "B"])
    b = _g(["End", "Start"], [(1, 0, "go")], ids=["n1", "n0"])
    assert graphs_equal(a, b) == (True, None)


def test_graphs_equal_reports_first_difference():
    a = _g(["Start", "End"], [(0, 1, "go")])
    ok, diff = graphs_equal(a, _g(["Start", "Stop"], [(0, 1, "go")]))
    assert not ok and "label" in diff
    ok, diff = graphs_equal(a, _g(["Start", "End"], [(0, 1, "stop")]))
    assert not ok and "relation" in diff
    ok, diff = graphs_equal(a, _g(["Start", "End", "X"], [(0, 1, "go")]))
    assert not ok and "entity count" in diff
