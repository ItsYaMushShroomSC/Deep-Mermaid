from deep_mermaid.graph.caps import FREE_TEXT_CAP, LABEL_CAP, MAX_ENTITIES, over_caps
from deep_mermaid.graph.schema import Entity, Graph, Relation


def n_words(s: str) -> int:  # stands in for the Qwen tokenizer: one token per word
    return len(s.split())


def words(n: int) -> str:
    return " ".join(["w"] * n)


def _mindmap(n: int) -> Graph:
    return Graph("mindmap", {}, [Entity("node", "x") for _ in range(n)])


def test_entity_cap_boundary():
    assert over_caps(_mindmap(MAX_ENTITIES), n_words) == []
    assert over_caps(_mindmap(MAX_ENTITIES + 1), n_words) == ["entities"]


def test_label_cap_covers_entities_and_relations():
    ok = Graph("flowchart", {}, [Entity("node", words(LABEL_CAP)), Entity("node", "b")], [Relation(0, 1, "solid", "go")])
    assert over_caps(ok, n_words) == []
    long_node = Graph("flowchart", {}, [Entity("node", words(LABEL_CAP + 1))])
    assert over_caps(long_node, n_words) == ["label"]
    long_edge = Graph("flowchart", {}, [Entity("node", "a"), Entity("node", "b")],
                      [Relation(0, 1, "solid", words(LABEL_CAP + 1))])
    assert over_caps(long_edge, n_words) == ["label"]


def test_free_text_cap_entity_and_graph_attrs():
    cls = lambda text: Graph("classDiagram", {}, [Entity("class", "A", {"members": text})])
    assert over_caps(cls(words(FREE_TEXT_CAP)), n_words) == []
    assert over_caps(cls(words(FREE_TEXT_CAP + 1)), n_words) == ["free_text"]
    gantt = Graph("gantt", {"title": words(FREE_TEXT_CAP + 1)}, [Entity("task", "t", {"timing": "3d"})])
    assert over_caps(gantt, n_words) == ["free_text"]


def test_free_text_ignores_categorical_attrs_and_other_types():
    # `shape` is categorical, and flowcharts have no free-text attrs: neither is counted
    g = Graph("flowchart", {}, [Entity("node", "a", {"shape": words(FREE_TEXT_CAP + 1)})])
    assert over_caps(g, n_words) == []


def test_reports_every_broken_cap():
    g = Graph("classDiagram", {}, [Entity("class", words(LABEL_CAP + 1), {"members": words(FREE_TEXT_CAP + 1)})]
              + [Entity("class", "x") for _ in range(MAX_ENTITIES)])
    assert over_caps(g, n_words) == ["entities", "label", "free_text"]
