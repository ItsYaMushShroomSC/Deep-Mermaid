from collections import Counter

import pytest

from deep_mermaid.config import Config, DatasetSpec, config_from_dict
from deep_mermaid.data.registry import load_examples
from deep_mermaid.data.splits import stratified_split


def make(n_by_type: dict[str, int]):
    return [{"id": f"{t}{i}", "text": f"{t} {i}", "code": f"{t}\n x{i}", "diagram_type": t, "source": "s"}
            for t, n in n_by_type.items() for i in range(n)]


def ids(split):
    return {k: [e["id"] for e in v] for k, v in split.items()}


def test_same_seed_same_split_different_seed_different():
    exs = make({"flowchart": 200, "gantt": 50})
    a = stratified_split(exs, (0.8, 0.1, 0.1), seed=0)
    b = stratified_split(exs, (0.8, 0.1, 0.1), seed=0)
    c = stratified_split(exs, (0.8, 0.1, 0.1), seed=1)
    assert ids(a) == ids(b)
    assert ids(a) != ids(c)


def test_ratios_per_type_and_partition():
    counts = {"flowchart": 537, "sequenceDiagram": 130, "mindmap": 13}
    exs = make(counts)
    out = stratified_split(exs, (0.8, 0.1, 0.1), seed=0)
    all_ids = [e["id"] for s in out.values() for e in s]
    assert sorted(all_ids) == sorted(e["id"] for e in exs)  # exact partition
    for t, n in counts.items():
        per = {s: Counter(e["diagram_type"] for e in v)[t] for s, v in out.items()}
        assert abs(per["val"] - n * 0.1) <= 1
        assert abs(per["test"] - n * 0.1) <= 1


def test_small_types_reach_val_and_test():
    out = stratified_split(make({"flowchart": 100, "kanban": 3, "pie": 2}), (0.8, 0.1, 0.1), seed=0)
    kinds = {s: {e["diagram_type"] for e in v} for s, v in out.items()}
    assert "kanban" in kinds["val"] and "kanban" in kinds["test"] and "kanban" in kinds["train"]
    assert sum(e["diagram_type"] == "pie" for v in out.values() for e in v) == 2


def test_adding_or_removing_a_type_does_not_change_other_types():
    full = make({"flowchart": 120, "mindmap": 15, "sequenceDiagram": 60, "stateDiagram": 40})
    without_mindmap = [e for e in full if e["diagram_type"] != "mindmap"]
    a = stratified_split(full, (0.8, 0.1, 0.1), seed=0)
    b = stratified_split(without_mindmap, (0.8, 0.1, 0.1), seed=0)
    for t in ("flowchart", "sequenceDiagram", "stateDiagram"):
        for s in ("train", "val", "test"):
            assert [e["id"] for e in a[s] if e["diagram_type"] == t] == \
                   [e["id"] for e in b[s] if e["diagram_type"] == t], (t, s)


def test_bad_ratios():
    with pytest.raises(ValueError):
        stratified_split(make({"a": 10}), (0.8, 0.1, 0.2), seed=0)


# --- registry-level: split depends on data.split_seed, not the training seed ---

ROWS = [{"prompt": f"draw flow {i}", "output": f"graph TD\n  A{i}-->B"} for i in range(60)] + \
       [{"prompt": f"draw seq {i}", "output": f"sequenceDiagram\n  A->>B: m{i}"} for i in range(20)] + \
       [{"prompt": f"draw usecase {i}", "output": f"usecase\n  actor U{i}"} for i in range(5)]


def fake_rows(spec, hf_split):
    return {"train": ROWS, "validation": ROWS[:5], "test": ROWS[5:10]}[hf_split]


def cfg_with(**overrides):
    base = {"data": {"datasets": [{"name": "fake/ds", "text_field": "prompt", "code_field": "output"}],
                     "include_types": ["flowchart", "sequenceDiagram"]}}
    return config_from_dict(base, [f"{k}={v}" for k, v in overrides.items()])


def test_training_seed_does_not_change_split():
    a, _ = load_examples(cfg_with(seed=1).data, fake_rows)
    b, _ = load_examples(cfg_with(seed=999).data, fake_rows)
    c, _ = load_examples(cfg_with(**{"data.split_seed": 5}).data, fake_rows)
    assert ids(a) == ids(b)
    assert ids(a) != ids(c)


def test_registry_filters_and_counts():
    splits, drops = load_examples(cfg_with().data, fake_rows)
    assert sum(len(v) for v in splits.values()) == 80
    assert drops == {"type_filter/other:usecase": 5}


def test_existing_hf_splits_used_unchanged():
    cfg = cfg_with(**{"data.datasets.0.splits": "{train: train, val: validation, test: test}"})
    splits, _ = load_examples(cfg.data, fake_rows)
    assert [e["text"] for e in splits["val"]] == [f"draw flow {i}" for i in range(5)]
    assert [e["text"] for e in splits["test"]] == [f"draw flow {i}" for i in range(5, 10)]
    assert len(splits["train"]) == 80


def test_half_specified_splits_rejected():
    cfg = cfg_with(**{"data.datasets.0.splits": "{train: train, val: validation, test: null}"})
    with pytest.raises(ValueError, match="both val and test"):
        load_examples(cfg.data, fake_rows)


# --- frozen split column (structured PR 1) ---

def frozen_rows(spec, hf_split):
    assert hf_split == "train"
    rows = [dict(r) for r in ROWS]
    for i, r in enumerate(rows):
        r["split"] = ("val", "test", "train", "train")[i % 4]
    return rows


def test_split_field_reads_column():
    cfg = cfg_with(**{"data.datasets.0.split_field": "split"})
    splits, _ = load_examples(cfg.data, frozen_rows)
    by_text = {ex["text"]: s for s, exs in splits.items() for ex in exs}
    for i, r in enumerate(frozen_rows(None, "train")):
        if "usecase" not in r["prompt"]:
            assert by_text[r["prompt"]] == r["split"]


def test_split_field_rejects_bad_value():
    def bad(spec, hf_split):
        rows = frozen_rows(spec, hf_split)
        rows[0]["split"] = "dev"
        return rows
    with pytest.raises(ValueError, match="not one of"):
        load_examples(cfg_with(**{"data.datasets.0.split_field": "split"}).data, bad)


def test_split_field_rejects_cross_split_duplicate():
    def dup(spec, hf_split):
        rows = frozen_rows(spec, hf_split)
        rows.append({**rows[0], "split": "train"})  # same (text, code) as a val row
        return rows
    with pytest.raises(ValueError, match="in both"):
        load_examples(cfg_with(**{"data.datasets.0.split_field": "split"}).data, dup)


# --- graph columns (structured PR 4a) ---

def graph_rows(spec, hf_split):
    rows = frozen_rows(spec, hf_split)
    for r in rows:
        r["graph"] = '{"diagram_type": "flowchart"}'
        r["output_renamed"] = "```mermaid\r\n" + r["output"].replace("A", "n0") + "  \r\n```"
    return rows


GRAPH_CFG = {"data.datasets.0.split_field": "split", "data.datasets.0.graph_field": "graph",
             "data.datasets.0.renamed_code_field": "output_renamed"}


def test_graph_fields_copied_and_renamed_code_normalized():
    splits, _ = load_examples(cfg_with(**GRAPH_CFG).data, graph_rows)
    exs = [ex for v in splits.values() for ex in v]
    assert exs and all(ex["graph"] == '{"diagram_type": "flowchart"}' for ex in exs)
    for ex in exs:
        assert ex["code_renamed"] == ex["code"].replace("A", "n0")  # fence, \r and trailing spaces gone


def test_graph_fields_absent_unless_configured():
    splits, _ = load_examples(cfg_with(**{"data.datasets.0.split_field": "split"}).data, graph_rows)
    assert all("graph" not in ex and "code_renamed" not in ex for v in splits.values() for ex in v)


def test_missing_graph_column_fails_fast():
    with pytest.raises(KeyError, match="graph_field"):
        load_examples(cfg_with(**GRAPH_CFG).data, frozen_rows)


def test_empty_graph_or_renamed_code_is_dropped_and_counted():
    def sparse(spec, hf_split):
        rows = graph_rows(spec, hf_split)
        rows[2]["graph"] = None
        rows[3]["output_renamed"] = "  \n"
        return rows
    splits, drops = load_examples(cfg_with(**GRAPH_CFG).data, sparse)
    assert drops["build/empty_graph"] == 1 and drops["build/empty_code_renamed"] == 1
    assert all(ex["graph"] and ex["code_renamed"] for v in splits.values() for ex in v)
