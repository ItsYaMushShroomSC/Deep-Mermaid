"""Description review (structured PR 4c): sampling, the review task on ClaudeJudge, and the report/apply logic."""

import csv
import importlib.util
import json
from collections import Counter
from pathlib import Path

import pytest

from deep_mermaid.config import JudgeConfig
from deep_mermaid.eval.judge import ClaudeJudge
from deep_mermaid.eval.review_prompt import OUTPUT_SCHEMA, REVIEW_VERSION, ReviewResult
from tests.test_judge import FakeMessages, NS, message

ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("review_graphs", ROOT / "scripts" / "review_graphs" / "review.py")
rv = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(rv)


# --- sampling ---------------------------------------------------------------------------

def test_allocate_is_proportional_with_a_minimum():
    assert rv.allocate({"train": 4240, "val": 529, "test": 530}) == {"train": 120, "val": 15, "test": 15}
    assert rv.allocate({"train": 906, "val": 38, "test": 40}) == {"train": 130, "val": 10, "test": 10}  # gantt
    assert rv.allocate({"train": 5, "val": 1, "test": 1}) == {"train": 5, "val": 1, "test": 1}  # fewer rows than 150


def test_draw_sample_is_stratified_and_seeded():
    rows = [{"row": i, "diagram_type": t, "split": s}
            for i, (t, s) in enumerate([(t, s) for t in ("flowchart", "gantt") for s, k in
                                        (("train", 400), ("val", 50), ("test", 50)) for _ in range(k)])]
    a, b = rv.draw_sample(rows), rv.draw_sample(rows)
    assert [r["row"] for r in a] == [r["row"] for r in b]
    assert Counter((r["diagram_type"], r["split"]) for r in a) == {
        (t, s): k for t in ("flowchart", "gantt") for s, k in (("train", 120), ("val", 15), ("test", 15))}
    assert len({r["row"] for r in a}) == len(a)


# --- the review task on ClaudeJudge --------------------------------------------------------

REVIEW_JSON = json.dumps({"issues": [{"kind": "missing", "what": "No Refund state"}], "match": "minor"})


def test_review_task_requests_and_parses(tmp_path):
    client = NS(messages=FakeMessages(lambda p: message(REVIEW_JSON)))
    j = ClaudeJudge(JudgeConfig(model="claude-sonnet-5-5", mode="sync"), client=client, cache_dir=tmp_path,
                    task=rv.review_task())
    rec = {"id": "v8:1", "text": "Order states incl. Refund", "ref": "", "pred": "stateDiagram-v2\n  A --> B",
           "diagram_type": "stateDiagram"}
    p = j.request_params(rec)
    assert p["system"] == rv.SYSTEM_PROMPT and p["output_config"]["format"]["schema"] == OUTPUT_SCHEMA
    assert "Order states incl. Refund" in p["messages"][0]["content"] and "A --> B" in p["messages"][0]["content"]
    [res] = j.judge([rec])
    assert isinstance(res.scores, ReviewResult) and res.scores.match == "minor"
    [again] = j.judge([rec])  # cached under the review version
    assert again.cached and again.scores.issues[0].what == "No Refund state"
    assert len(client.messages.created) == 1
    assert json.loads((tmp_path / "judgments.jsonl").read_text().splitlines()[0])["prompt_version"] == REVIEW_VERSION


def test_review_schema_matches_model():
    assert set(OUTPUT_SCHEMA["required"]) == set(ReviewResult.model_fields)
    with pytest.raises(Exception):
        ReviewResult.model_validate_json(json.dumps({"issues": [], "match": "maybe"}))


# --- sheet, report, apply ------------------------------------------------------------------

def reviews():
    out = []
    for t in ("flowchart", "gantt"):
        for i in range(40):
            match = "major" if i < 4 else "minor" if i < 14 else "yes"
            split = "test" if i % 10 == 0 else "val" if i % 10 == 1 else "train"
            out.append({"id": f"{t}:{i}", "row": len(out), "diagram_type": t, "split": split, "match": match,
                        "issues": [], "error": None})
    return out


def test_pick_for_check_takes_every_major_and_some_minors():
    picked = rv.pick_for_check(reviews(), n_minor=5)
    assert sum(r["match"] == "major" for r in picked) == 8 and sum(r["match"] == "minor" for r in picked) == 5


def test_wilson_interval():
    lo, hi = rv.wilson(5, 100)
    assert lo < 0.05 < hi and round(lo, 3) == 0.022 and round(hi, 3) == 0.112
    assert rv.wilson(0, 150)[0] == 0.0


def test_summary_and_drops_keep_test_rows(tmp_path):
    rs = reviews()
    labels = {r["id"]: r["id"].endswith((":0", ":1", ":2")) for r in rs if r["match"] in ("major", "minor")}
    s = rv.summarize(rs, labels)
    assert s["types"]["flowchart"]["confirmed_major"] == 3 and s["types"]["flowchart"]["n"] == 40
    assert s["precision"]["major"] == {"checked": 8, "real": 6, "precision": 0.75}
    drop = rv.rows_to_drop(rs, labels)
    assert {r["split"] for r in drop} <= {"train", "val"}  # :0 is a test row: confirmed but kept
    assert sorted(r["id"] for r in drop) == ["flowchart:1", "flowchart:2", "gantt:1", "gantt:2"]
    assert "gantt" in rv.format_report(s)


def test_read_labels_requires_yes_or_no(tmp_path):
    path = tmp_path / "sheet.csv"
    with open(path, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, rv.SHEET_COLUMNS)
        w.writeheader()
        w.writerow({c: "" for c in rv.SHEET_COLUMNS} | {"id": "a", "real": "Yes"})
        w.writerow({c: "" for c in rv.SHEET_COLUMNS} | {"id": "b", "real": "no "})
    assert rv.read_labels(path) == {"a": True, "b": False}
    with open(path, "a", newline="", encoding="utf-8") as f:
        csv.writer(f).writerow(["c"] + [""] * (len(rv.SHEET_COLUMNS) - 1))
    with pytest.raises(SystemExit):
        rv.read_labels(path)


def test_import_agent_reviews_checks_ids_and_schema():
    sample = [{"id": f"v8:{i}", "row": i, "diagram_type": "gantt", "split": "train"} for i in range(3)]
    ok = lambda i, m="yes": json.dumps({"id": f"v8:{i}", "issues": [], "match": m})
    reviews, problems = rv.import_agent_reviews(sample, {"gantt": [ok(0), ok(1, "major"), ok(2, "minor")]})
    assert problems == [] and [r["match"] for r in reviews] == ["yes", "major", "minor"]
    bad = [ok(0), json.dumps({"id": "v8:1", "issues": [], "match": "maybe"}), ok(9)]
    reviews, problems = rv.import_agent_reviews(sample, {"gantt": bad})
    assert [r["error"] for r in reviews] == [None, "missing", "missing"]
    assert any("line 2" in p for p in problems) and any("not in the sample" in p for p in problems)


def test_fix_er_label_quotes_only_touches_unbalanced_lines():
    code = ('erDiagram\n  Customer ||--o{ Booking : "makes\n  Flight ||--o{ Booking: hasBooking"\n'
            '  A ||--|| B : owns\n  C }o--o{ D : "is part of"')
    assert rv.fix_er_label_quotes(code).split("\n") == [
        "erDiagram", '  Customer ||--o{ Booking : "makes"', '  Flight ||--o{ Booking : "hasBooking"',
        "  A ||--|| B : owns", '  C }o--o{ D : "is part of"']


def test_rows_fixed_by_a_rule_are_not_dropped():
    rs = reviews()
    labels = {r["id"]: True for r in rs if r["match"] == "major"}
    fixed = {r["row"] for r in rs if r["id"] == "flowchart:2"}
    assert "flowchart:2" not in {r["id"] for r in rv.rows_to_drop(rs, labels, fixed)}


def test_swallowed_line_check():
    from deep_mermaid.graph.checks import check_row
    from deep_mermaid.graph.extract import ExtractResult
    from deep_mermaid.graph.schema import Entity, Graph, Relation
    g = Graph("erDiagram", entities=[Entity("entity", "A"), Entity("entity", "B")],
              relations=[Relation(0, 1, "rel", "makes\n  C ||--o{ B: has")])
    assert "swallowed_line" in check_row("erDiagram", "erDiagram", ExtractResult(g))
