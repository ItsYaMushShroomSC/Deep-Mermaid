"""Move eval results between a W&B training run and local files.

    # 1. download the predictions an evaluate.py run logged (W&B table test/predictions)
    python scripts/wandb_eval.py fetch-predictions --run deep-mermer/deep-mermaid/<run_id> --out predictions.jsonl

    # 2. judge them (no regeneration, so exactly the logged outputs are scored)
    python scripts/judge.py --predictions predictions.jsonl --out judgments.json

    # 3. add the judge scores to the run (needs permission to update that run)
    python scripts/wandb_eval.py log-judge --run deep-mermer/deep-mermaid/<run_id> \
        --predictions predictions.jsonl --judgments judgments.json [--dry-run]

log-judge writes only test/judge/* summary keys (same format as
deep_mermaid.evaluation.summary_keys) and re-logs test/predictions with the
judge_overall column filled in; the existing deterministic test/* keys are not
touched. It refuses to run unless the run's generation config is the reported
setting (T=1.0, seed 0, 1 sample), the only one allowed to write plain test/* keys.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from deep_mermaid.data.preprocess import example_id  # noqa: E402

TABLE_KEY = "test/predictions"
COLUMNS = ["type", "sample", "prompt", "reference", "prediction", "valid", "judge_overall"]


def _api():
    import wandb

    return wandb.Api(timeout=60)


def fetch_predictions(run_path: str, out: Path, source: str) -> int:
    run = _api().run(run_path)
    arts = [a for a in run.logged_artifacts() if a.type == "run_table" and "testpredictions" in a.name]
    if not arts:
        print(f"run {run_path} has no logged {TABLE_KEY} table")
        return 1
    table = arts[-1].get(TABLE_KEY)  # latest version
    recs = []
    for row in table.data:
        d = dict(zip(table.columns, row))
        recs.append({
            # Example.id is sha1(source, text, code) over the normalized text/code the table holds.
            "id": example_id(source, d["prompt"], d["reference"]),
            "text": d["prompt"], "ref": d["reference"], "pred": d["prediction"] or "",
            "diagram_type": d["type"], "sample": d["sample"], "valid": d["valid"], "source": source,
        })
    dup = sum(c > 1 for c in Counter((r["id"], r["sample"]) for r in recs).values())
    if dup:
        print(f"warning: {dup} duplicate (id, sample) pairs")
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", encoding="utf-8") as f:
        for r in recs:
            f.write(json.dumps(r) + "\n")
    print(f"wrote {len(recs)} records to {out} "
          f"({sum(bool(r['valid']) for r in recs)} valid; types {dict(Counter(r['diagram_type'] for r in recs))})")
    return 0


def judge_summary_keys(summary: dict, prefix: str = "test") -> dict:
    keys = {f"{prefix}/judge/{k}": v for k, v in summary["overall"].items() if isinstance(v, (int, float))}
    for t, block in summary["per_type"].items():
        keys.update({f"{prefix}/judge/{t}/{k}": v for k, v in block.items() if isinstance(v, (int, float))})
    return keys


def log_judge(run_path: str, predictions: Path, judgments: Path, dry_run: bool) -> int:
    records = [json.loads(line) for line in open(predictions, encoding="utf-8") if line.strip()]
    res = json.loads(judgments.read_text(encoding="utf-8"))
    summary, js = res["summary"], res["judgments"]
    if len(js) != len(records):
        print(f"{len(js)} judgments for {len(records)} predictions: not the same file pair")
        return 1
    mismatched = sum(j["id"] != r["id"] for j, r in zip(js, records))
    if mismatched:
        print(f"{mismatched} judgments don't line up with the predictions by id")
        return 1

    gen = _api().run(run_path).config.get("generation", {})
    if not (gen.get("temperature") == 1.0 and gen.get("seed") == 0 and gen.get("n_samples", 1) == 1):
        print(f"run generation config {gen} is not the reported setting (T=1.0, seed 0, 1 sample)")
        return 1

    keys = judge_summary_keys(summary)
    print(f"{len(keys)} summary keys; overall={keys.get('test/judge/overall')}")
    if dry_run:
        return 0

    import wandb

    entity, project, run_id = run_path.split("/")
    run = wandb.init(entity=entity, project=project, id=run_id, resume="must")
    try:
        run.summary.update(keys)
        rows = [[r["diagram_type"], r["sample"], r["text"], r["ref"], r["pred"], r.get("valid"),
                 j["scores"]["overall"] if j.get("scores") else None] for r, j in zip(records, js)]
        run.log({TABLE_KEY: wandb.Table(columns=COLUMNS, data=rows)})
    finally:
        run.finish()
    print(f"logged test/judge/* to {run_path}")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    f = sub.add_parser("fetch-predictions", help="download a run's test/predictions table as JSONL")
    f.add_argument("--run", required=True, help="entity/project/run_id")
    f.add_argument("--out", required=True, type=Path)
    f.add_argument("--source", default="Deep-Mermaid-SCJ/MermaidDatasetFixed",
                   help="dataset name the run trained on (used to rebuild Example ids)")
    lj = sub.add_parser("log-judge", help="add judge scores to a run's summary")
    lj.add_argument("--run", required=True, help="entity/project/run_id")
    lj.add_argument("--predictions", required=True, type=Path)
    lj.add_argument("--judgments", required=True, type=Path, help="scripts/judge.py --out file")
    lj.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    if args.cmd == "fetch-predictions":
        return fetch_predictions(args.run, args.out, args.source)
    return log_judge(args.run, args.predictions, args.judgments, args.dry_run)


if __name__ == "__main__":
    sys.exit(main())
