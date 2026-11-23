"""Check the LLM judge against human scores (docs/plans/06-evaluate.md, decision 8).

    # 1. export a labelling sheet: 7 predictions per diagram type (sample 0), seeded
    python scripts/agreement.py export --predictions <eval dir>/predictions.jsonl --out agreement_sheet.csv

    # 2. each rater fills completeness / relations / type_fit / overall with 1-5 in their own copy

    # 3. compare with the judge (judgments.json is written by evaluate.py, or use judge.py --out)
    python scripts/agreement.py score --judgments <eval dir>/judgments.json --sheet alice.csv --sheet bob.csv

Rule from PR 4: if the judge's `overall` agreement is poor (Spearman < 0.5 or
within-1 < 80%), switch eval.judge.model to claude-sonnet-5-5 and re-check.
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from deep_mermaid.eval.agreement import agreement  # noqa: E402
from deep_mermaid.eval.judge_prompt import SCORE_FIELDS  # noqa: E402

SHEET_COLUMNS = ["id", "diagram_type", "description", "reference", "prediction", *SCORE_FIELDS, "notes"]


def export_sheet(records: list[dict], per_type: int = 7, seed: int = 0) -> list[dict]:
    """``per_type`` sample-0 predictions per diagram type, seeded, as sheet rows (scores blank)."""
    by_type = defaultdict(list)
    for r in records:
        if r.get("sample", 0) == 0:
            by_type[r["diagram_type"]].append(r)
    rows = []
    for t in sorted(by_type):
        pool = sorted(by_type[t], key=lambda r: r["id"])
        for r in random.Random(f"{seed}:{t}").sample(pool, min(per_type, len(pool))):
            rows.append({"id": r["id"], "diagram_type": t, "description": r["text"], "reference": r["ref"],
                         "prediction": r["pred"], **{f: "" for f in SCORE_FIELDS}, "notes": ""})
    return rows


def read_sheet(path: str | Path) -> tuple[dict[str, dict[str, int]], int]:
    """({id: {field: score}} for fully scored rows, number of incomplete rows skipped)."""
    scored, skipped = {}, 0
    # utf-8-sig: Excel prefixes saved CSVs with a byte-order mark, which would rename the "id" column.
    with open(path, newline="", encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            try:
                vals = {fld: int(row[fld]) for fld in SCORE_FIELDS}
            except (KeyError, ValueError, TypeError):
                skipped += 1
                continue
            if not all(1 <= v <= 5 for v in vals.values()):
                skipped += 1
                continue
            scored[row["id"]] = vals
    return scored, skipped


def judge_scores(judgments: list[dict]) -> dict[str, dict[str, int]]:
    """{id: scores} for sample 0 (the predictions on the sheet)."""
    out = {}
    for j in judgments:
        if j.get("sample", 0) == 0 and j.get("scores"):
            out[j["id"]] = {f: j["scores"][f] for f in SCORE_FIELDS}
    return out


def score(judge: dict[str, dict[str, int]], sheets: list[dict[str, dict[str, int]]]) -> dict:
    """Agreement per field: judge vs each rater, judge vs the raters' mean, and rater vs rater."""
    out = {}
    for f in SCORE_FIELDS:
        res = {}
        for i, sheet in enumerate(sheets):
            ids = sorted(set(sheet) & set(judge))
            res[f"judge_vs_rater{i + 1}"] = agreement([judge[k][f] for k in ids], [sheet[k][f] for k in ids])
        if len(sheets) >= 2:
            ids = sorted(set.intersection(*(set(s) for s in sheets)) & set(judge))
            mean = [sum(s[k][f] for s in sheets) / len(sheets) for k in ids]  # unrounded: no tie-rounding bias
            res["judge_vs_mean"] = agreement([judge[k][f] for k in ids], mean)
            ids2 = sorted(set(sheets[0]) & set(sheets[1]))
            res["rater1_vs_rater2"] = agreement([sheets[0][k][f] for k in ids2], [sheets[1][k][f] for k in ids2])
        out[f] = res
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    ex = sub.add_parser("export", help="write a labelling sheet")
    ex.add_argument("--predictions", required=True)
    ex.add_argument("--out", default="agreement_sheet.csv")
    ex.add_argument("--per-type", type=int, default=7)
    ex.add_argument("--seed", type=int, default=0)
    sc = sub.add_parser("score", help="compare filled sheets with the judge")
    sc.add_argument("--judgments", required=True, help="judgments.json from evaluate.py, or judge.py --out JSON")
    sc.add_argument("--sheet", action="append", required=True, help="a filled sheet (repeat for each rater)")
    args = ap.parse_args()

    if args.cmd == "export":
        records = [json.loads(line) for line in open(args.predictions, encoding="utf-8") if line.strip()]
        rows = export_sheet(records, args.per_type, args.seed)
        with open(args.out, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=SHEET_COLUMNS)
            w.writeheader()
            w.writerows(rows)
        print(f"wrote {len(rows)} rows to {args.out}; give each rater their own copy")
        return 0

    data = json.loads(Path(args.judgments).read_text())
    judge = judge_scores(data["judgments"] if isinstance(data, dict) else data)
    sheets = []
    for path in args.sheet:
        scored, skipped = read_sheet(path)
        print(f"{path}: {len(scored)} scored rows" + (f", {skipped} incomplete rows skipped" if skipped else ""))
        sheets.append(scored)
    results = score(judge, sheets)
    print(f"\n{'field':14s}{'comparison':20s}{'n':>5s}{'spearman':>10s}{'within_1':>10s}{'exact':>8s}")
    for f, res in results.items():
        for name, a in res.items():
            sp = "-" if a["spearman"] is None else f"{a['spearman']:.2f}"
            w1 = "-" if a["within_1"] is None else f"{a['within_1']:.0%}"
            exa = "-" if a["exact"] is None else f"{a['exact']:.0%}"
            print(f"{f:14s}{name:20s}{a['n']:5d}{sp:>10s}{w1:>10s}{exa:>8s}")
    ov = results["overall"].get("judge_vs_mean") or results["overall"]["judge_vs_rater1"]
    poor = ov["spearman"] is None or ov["spearman"] < 0.5 or (ov["within_1"] or 0) < 0.8
    print("\noverall: " + ("POOR agreement -> try eval.judge.model=claude-sonnet-5-5 and re-check" if poor
                           else "agreement OK (Spearman >= 0.5, within-1 >= 80%)"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
