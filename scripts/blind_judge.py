"""Blind, reference-free judge (prompt v2) on the dataset references and a model's predictions.

    # dry run: 14 examples spread across types, sync mode
    python scripts/blind_judge.py --predictions results/baseline-v1/test/predictions.jsonl \
        --out-dir results/judge-v2/test --limit 14 --mode sync

    # full run (one shuffled batch holding both runs)
    python scripts/blind_judge.py --predictions results/baseline-v1/test/predictions.jsonl \
        --out-dir results/judge-v2/test

    # several models in one batch (plan 007: baseline vs. the full structure-aware model)
    python scripts/blind_judge.py --run baseline=<baseline eval dir>/predictions.jsonl \
        --run structured=<pipeline eval dir>/predictions.jsonl --out-dir results/structured-vs-baseline/test

From --predictions it builds two runs over the same examples:
  reference: each record's dataset reference, graded as if it were the answer
  model:     each record's model prediction
With --run NAME=PATH (repeatable) every file is its own run, plus "reference" built
from the first run's records (--no-reference leaves it out). The judge never sees the
reference alongside a prediction, and all runs' calls are mixed into one batch under
opaque ids, so it cannot tell the runs apart.
Scores: prompt_adherence and readability (request + diagram), and
logical_coherence (diagram only). See deep_mermaid/eval/blind_judge.py.

Writes <out-dir>/<run>/judgments.json (summary + per-example scores and reasons)
and <out-dir>/comparison.md (means and score distributions side by side).
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from deep_mermaid.config import load_config  # noqa: E402
from deep_mermaid.eval.blind_judge import (  # noqa: E402
    PROMPT_VERSION, SCORE_FIELDS, BlindJudge, calls_for, format_summary, judgments_for, summarize,
)
from deep_mermaid.eval.judge import fmt_usd  # noqa: E402


def spread_sample(records: list[dict], n: int) -> list[dict]:
    by_type: dict[str, list[dict]] = {}
    for r in records:
        by_type.setdefault(r["diagram_type"], []).append(r)
    queues, out, i = list(by_type.values()), [], 0
    while len(out) < n and any(queues):
        q = queues[i % len(queues)]
        if q:
            out.append(q.pop(0))
        i += 1
    return out


def parse_runs(specs: list[str]) -> dict[str, str]:
    """["baseline=a.jsonl", "structured=b.jsonl"] -> {"baseline": "a.jsonl", ...} (order kept)."""
    runs: dict[str, str] = {}
    for spec in specs:
        name, sep, path = spec.partition("=")
        name = name.strip()
        if not sep or not name or not path:
            raise ValueError(f"--run takes NAME=PATH, got {spec!r}")
        if name in runs or name == "reference":
            raise ValueError(f"run name {name!r} is used twice or reserved")
        runs[name] = path
    return runs


def load_runs(sources: dict[str, str], limit=None, reference: bool = True) -> dict[str, list[dict]]:
    """{run name: records}. "reference" (first) holds the first run's references as predictions.

    Only sample 0 of each file is judged. With ``limit`` every run keeps the same examples:
    the first run's spread sample."""
    runs: dict[str, list[dict]] = {}
    for name, path in sources.items():
        with open(path, encoding="utf-8") as f:
            runs[name] = [r for r in map(json.loads, (line for line in f if line.strip())) if r.get("sample", 0) == 0]
    names = list(runs)
    if limit:
        runs[names[0]] = spread_sample(runs[names[0]], limit)
        keep = {r["id"] for r in runs[names[0]]}
        for name in names[1:]:
            runs[name] = [r for r in runs[name] if r["id"] in keep]
    first = runs[names[0]]
    if not reference:
        return runs
    # Every reference is valid Mermaid (cleaned dataset; README "Baseline results").
    return {"reference": [{**r, "pred": r["ref"], "valid": True} for r in first], **runs}


def comparison_md(summaries: dict[str, dict], meta: dict) -> str:
    runs = list(summaries)
    lines = [f"# Blind judge ({PROMPT_VERSION}) results", "",
             f"Judge: {meta['model']}, effort {meta['effort']}, {meta['mode']} mode. "
             "Source predictions: " + ", ".join(f"`{p}`" for p in meta["predictions"]) + ".", "",
             "The judge never sees the reference next to a prediction and cannot tell the runs apart. "
             "`prompt_adherence` and `readability` are graded from the request + diagram; "
             "`logical_coherence` from the diagram alone. Scores are 1-5. "
             "Cells are `" + " / ".join(runs) + "`.", ""]

    def mean(b: dict, f: str) -> str:
        m = b[f]["mean"]
        return f"{m:.2f}" if m is not None else "-"

    for view, title in (("all", "All diagrams"), ("valid_only", "Syntactically valid diagrams only")):
        if view == "valid_only" and not all("valid_only" in s for s in summaries.values()):
            continue
        get = (lambda s: s) if view == "all" else (lambda s: s["valid_only"])
        lines += [f"## Means: {title.lower()}", "",
                  "| Type | n (" + " / ".join(runs) + ") | " + " | ".join(SCORE_FIELDS) + " |",
                  "|---|---|" + "---|" * len(SCORE_FIELDS)]
        types = list(get(summaries[runs[0]])["per_type"])
        for t in [*types, "overall"]:
            blocks = [get(summaries[r])["overall"] if t == "overall" else get(summaries[r])["per_type"].get(t)
                      for r in runs]
            if any(b is None for b in blocks):
                continue
            name = f"**{t}**" if t == "overall" else t
            n = " / ".join(str(b["n"]) for b in blocks)
            cells = [" / ".join(mean(b, f) for b in blocks) for f in SCORE_FIELDS]
            lines.append(f"| {name} | {n} | " + " | ".join(cells) + " |")
        lines.append("")

    lines += ["## Score distributions (all diagrams, overall)", "",
              "Count of examples receiving each score.", "",
              "| Score | Run | 1 | 2 | 3 | 4 | 5 | errors |", "|---|---|---|---|---|---|---|---|"]
    for f in SCORE_FIELDS:
        for r in runs:
            b = summaries[r]["overall"][f]
            d = b["distribution"]
            lines.append(f"| {f} | {r} | " + " | ".join(str(d[str(s)]) for s in range(1, 6)) + f" | {b['n_error']} |")
    lines += ["", "Per-type distributions are in each run's `judgments.json` under "
              "`summary.per_type.<type>.<score>.distribution`.", ""]
    return "\n".join(lines)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="configs/baseline.yaml")
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--predictions", help="predictions JSONL with id/text/ref/pred/diagram_type (run 'model')")
    src.add_argument("--run", action="append", metavar="NAME=PATH",
                     help="a named run's predictions JSONL; repeat for several models in one batch")
    ap.add_argument("--no-reference", action="store_true", help="with --run: don't judge the references")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--limit", type=int, default=None, help="judge only N examples, spread across types")
    ap.add_argument("--mode", choices=["batch", "sync"], default=None)
    ap.add_argument("--cache-dir", default="outputs/judge_cache_v2")
    ap.add_argument("--rejudge-errors", action="store_true")
    ap.add_argument("--yes", action="store_true", help="run even if the projected cost is above the limit")
    ap.add_argument("overrides", nargs="*", help="dotted overrides, e.g. eval.judge.effort=low")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)
    logging.getLogger("httpx2").setLevel(logging.WARNING)

    cfg = load_config(args.config, args.overrides).eval.judge
    if args.mode:
        cfg.mode = args.mode

    try:
        sources = parse_runs(args.run) if args.run else {"model": args.predictions}
    except ValueError as e:
        ap.error(str(e))
    runs = load_runs(sources, args.limit, reference=not args.no_reference)
    judge = BlindJudge(cfg, args.cache_dir)
    all_calls = [c for recs in runs.values() for c in calls_for(recs)]
    pending = judge.to_send(all_calls, rejudge_errors=args.rejudge_errors)
    n, lo, hi = judge.estimate(pending)
    print(f"{len(all_calls)} judge calls for {sum(map(len, runs.values()))} diagrams; "
          f"{len(all_calls) - n} cached or shared, {n} to send to {cfg.model} ({cfg.mode} mode)")
    if n:
        print(f"  projected cost {fmt_usd(lo)}-{fmt_usd(hi)}")
        if n > cfg.confirm_above and (hi is None or hi > cfg.max_cost_usd) and not args.yes:
            print(f"Projected cost is above eval.judge.max_cost_usd=${cfg.max_cost_usd:.2f}; re-run with --yes.")
            return 1
        judge.run(pending)

    out_dir = Path(args.out_dir)
    summaries = {}
    for name, recs in runs.items():
        rows = judgments_for(recs, judge)
        summary = summarize(rows)
        summaries[name] = summary
        (out_dir / name).mkdir(parents=True, exist_ok=True)
        (out_dir / name / "judgments.json").write_text(json.dumps({
            "prompt_version": PROMPT_VERSION, "model": cfg.model, "effort": cfg.effort,
            "predictions": sources.get(name, sources[next(iter(sources))]), "run": name, "summary": summary,
            "judgments": rows,
        }, indent=1), encoding="utf-8")
        print()
        print(format_summary(summary, f"{name}: mean scores (1-5)"))
    meta = {"model": cfg.model, "effort": cfg.effort, "mode": cfg.mode, "predictions": list(sources.values())}
    (out_dir / "comparison.md").write_text(comparison_md(summaries, meta), encoding="utf-8")
    cost = judge.actual_cost_usd()
    u = judge.usage
    print(f"\nThis run: {u['input_tokens']} input + {u['output_tokens']} output tokens"
          + (f" = {fmt_usd(cost)}" if cost is not None else ""))
    print("wrote " + ", ".join(f"{out_dir}/{name}/judgments.json" for name in runs) + f", {out_dir}/comparison.md")
    return 0


if __name__ == "__main__":
    sys.exit(main())
