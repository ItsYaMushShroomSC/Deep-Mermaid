"""scripts/agreement.py: export a labelling sheet, score it against the judge."""

import csv

from deep_mermaid.eval.agreement import agreement
from deep_mermaid.eval.judge_prompt import SCORE_FIELDS
from scripts.agreement import SHEET_COLUMNS, export_sheet, judge_scores, read_sheet, score


def recs(n_per_type=10, types=("flowchart", "erDiagram", "mindmap")):
    out = []
    for t in types:
        for i in range(n_per_type):
            for s in (0, 1):
                out.append({"id": f"{t}-{i}", "sample": s, "text": f"d {i}", "ref": "r", "pred": f"p{s}",
                            "diagram_type": t})
    return out


def test_export_seven_per_type_sample_zero_deterministic():
    rows = export_sheet(recs(), per_type=7, seed=0)
    assert len(rows) == 21 and all(r["prediction"] == "p0" for r in rows)
    assert {t: sum(r["diagram_type"] == t for r in rows) for t in ("flowchart", "erDiagram", "mindmap")} == \
        {"flowchart": 7, "erDiagram": 7, "mindmap": 7}
    assert rows == export_sheet(recs(), per_type=7, seed=0) and rows != export_sheet(recs(), per_type=7, seed=1)
    assert list(rows[0]) == SHEET_COLUMNS and all(rows[0][f] == "" for f in SCORE_FIELDS)
    small = export_sheet(recs(n_per_type=3), per_type=7)                # fewer than 7 available: take all
    assert len(small) == 9


def _write(path, rows):
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=SHEET_COLUMNS)
        w.writeheader()
        w.writerows(rows)


def test_read_sheet_skips_incomplete_rows(tmp_path):
    rows = export_sheet(recs(), per_type=2)
    for r in rows[:4]:
        r.update({f: "3" for f in SCORE_FIELDS})
    rows[4].update({"completeness": "4"})                                 # partially filled
    rows[5].update({f: "9" for f in SCORE_FIELDS})                         # out of range
    _write(tmp_path / "s.csv", rows)
    scored, skipped = read_sheet(tmp_path / "s.csv")
    assert len(scored) == 4 and skipped == 2


def test_score_matches_agreement_per_field(tmp_path):
    ids = [f"x{i}" for i in range(6)]
    judge = {i: {f: v for f in SCORE_FIELDS} for i, v in zip(ids, [1, 2, 3, 4, 5, 5])}
    rater1 = {i: {f: v for f in SCORE_FIELDS} for i, v in zip(ids, [1, 2, 3, 4, 4, 5])}
    rater2 = {i: {f: v for f in SCORE_FIELDS} for i, v in zip(ids, [2, 2, 3, 3, 5, 5])}
    res = score(judge, [rater1, rater2])
    assert res["overall"]["judge_vs_rater1"] == agreement([1, 2, 3, 4, 5, 5], [1, 2, 3, 4, 4, 5])
    assert res["overall"]["rater1_vs_rater2"] == agreement([1, 2, 3, 4, 4, 5], [2, 2, 3, 3, 5, 5])
    assert set(res) == set(SCORE_FIELDS) and "judge_vs_mean" in res["overall"]


def test_judge_scores_use_sample_zero():
    js = [{"id": "a", "sample": 0, "scores": {f: 2 for f in SCORE_FIELDS} | {"reasons": "x"}},
          {"id": "a", "sample": 1, "scores": {f: 5 for f in SCORE_FIELDS}},
          {"id": "b", "sample": 0, "scores": None}]
    assert judge_scores(js) == {"a": {f: 2 for f in SCORE_FIELDS}}


def test_read_sheet_handles_excel_bom(tmp_path):
    rows = export_sheet(recs(), per_type=1)
    for r in rows:
        r.update({f: "4" for f in SCORE_FIELDS})
    p = tmp_path / "excel.csv"
    with open(p, "w", newline="", encoding="utf-8-sig") as f:      # what Excel writes
        w = csv.DictWriter(f, fieldnames=SHEET_COLUMNS)
        w.writeheader()
        w.writerows(rows)
    scored, skipped = read_sheet(p)
    assert len(scored) == len(rows) and skipped == 0 and set(scored) == {r["id"] for r in rows}


def test_judge_vs_mean_uses_unrounded_mean():
    ids = ["a", "b", "c", "d"]
    judge = {i: {f: v for f in SCORE_FIELDS} for i, v in zip(ids, [2, 3, 4, 5])}
    r1 = {i: {f: v for f in SCORE_FIELDS} for i, v in zip(ids, [2, 3, 4, 5])}
    r2 = {i: {f: v for f in SCORE_FIELDS} for i, v in zip(ids, [3, 4, 5, 4])}
    res = score(judge, [r1, r2])
    assert res["overall"]["judge_vs_mean"] == agreement([2, 3, 4, 5], [2.5, 3.5, 4.5, 4.5])
