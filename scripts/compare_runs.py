"""Side-by-side comparison of evaluated models (docs/plans/structured/007-pipeline-eval.md, step 6).

    python scripts/compare_runs.py \
        --run baseline=outputs/baseline/<run>/eval/test-t0.0-s0 \
        --run structured=outputs/pipeline/<p1>+<p2>/eval/test-t0.0-s0 \
        --judge-dir results/structured-vs-baseline/test \
        --out results/structured-vs-baseline/test/comparison.md

Each --run is an evaluate.py output folder (metrics.json + predictions.jsonl). --judge-dir is a
scripts/blind_judge.py output folder holding <run name>/judgments.json for the same run names
(and "reference", if it was judged). Writes one Markdown file:
- text metrics on renamed code (the headline), overall and per type, with n
- how many predictions could be renamed
- blind v2 judge means
- pipeline health for the full model (graphs cut / unserializable, Part 1 type accuracy)
- appendix: text metrics on raw code
Cells are `<run 1> / <run 2> / ...` in --run order.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Optional

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

TEXT_KEYS = ("validity", "type_acc", "bleu", "chrf", "exact_match")
PCT = {"validity", "type_acc", "exact_match", "renamed", "invalid_as_written", "valid_not_renamed", "graph_type_acc"}
RENAME_KEYS = ("renamed", "invalid_as_written", "valid_not_renamed")
HEALTH_KEYS = ("graph_type_acc", "cut", "unserializable")
JUDGE_KEYS = ("prompt_adherence", "logical_coherence", "readability")


def fmt(key: str, v) -> str:
    if v is None:
        return "-"
    if key in PCT:
        return f"{100 * v:.1f}%"
    if isinstance(v, float):
        return f"{v:.2f}" if key in JUDGE_KEYS else f"{v:.1f}"
    return str(v)


def load_run(d: Path) -> dict:
    d = Path(d)
    metrics = json.loads((d / "metrics.json").read_text(encoding="utf-8"))
    ids = []
    pred = d / "predictions.jsonl"
    if pred.exists():
        with open(pred, encoding="utf-8") as f:
            ids = [r["id"] for r in map(json.loads, (line for line in f if line.strip())) if r.get("sample", 0) == 0]
    return {"dir": str(d), "metrics": metrics, "ids": ids}


def load_judge(judge_dir: Optional[Path], names: list[str]) -> dict[str, dict]:
    """{run name: blind-judge summary} for the runs (and "reference") judged under judge_dir."""
    out = {}
    if judge_dir is None:
        return out
    for name in ["reference", *names]:
        p = Path(judge_dir) / name / "judgments.json"
        if p.exists():
            out[name] = json.loads(p.read_text(encoding="utf-8"))["summary"]
    return out


def _types(blocks: list[Optional[dict]]) -> list[str]:
    seen: list[str] = []
    for b in blocks:
        for t in (b or {}).get("per_type", {}):
            if t not in seen:
                seen.append(t)
    return sorted(seen)


def table(title: str, names: list[str], blocks: list[Optional[dict]], keys: tuple[str, ...], note: str = "",
          ns: Optional[list[Optional[dict]]] = None) -> list[str]:
    """One Markdown table: a row per type (+ overall), a column per key, cells `run1 / run2 / ...`.
    ``ns``: blocks to read each row's n from (default: ``blocks``)."""
    if all(b is None for b in blocks):
        return []
    ns = ns or blocks
    lines = [f"## {title}", ""]
    if note:
        lines += [note, ""]
    lines += ["| Type | n | " + " | ".join(keys) + " |", "|---|---|" + "---|" * len(keys)]

    def get(b: Optional[dict], t: str) -> Optional[dict]:
        if b is None:
            return None
        return b["overall"] if t == "overall" else b.get("per_type", {}).get(t)

    for t in [*_types(blocks), "overall"]:
        rows = [get(b, t) for b in blocks]
        nrow = [get(b, t) for b in ns]
        n = " / ".join(str(r["n"]) if r and "n" in r else "-" for r in nrow)
        cells = []
        for k in keys:
            vals = []
            for r in rows:
                v = None if r is None else r.get(k)
                vals.append(fmt(k, v["mean"] if isinstance(v, dict) and "mean" in v else v))
            cells.append(" / ".join(vals))
        name = f"**{t}**" if t == "overall" else t
        lines.append(f"| {name} | {n} | " + " | ".join(cells) + " |")
    return lines + [""]


def comparison_md(runs: dict[str, dict], judge: dict[str, dict]) -> str:
    names = list(runs)
    ms = [runs[n]["metrics"] for n in names]
    lines = ["# Model comparison", "", "Cells are `" + " / ".join(names) + "`.", ""]
    lines += ["| Run | Eval folder | Split | Decoding | n | Text metrics on |", "|---|---|---|---|---|---|"]
    for name, m in zip(names, ms):
        lines.append(f"| {name} | `{runs[name]['dir']}` | {m['split']} | {m.get('tag', '-')} | {m['n']} | "
                     f"{m.get('text_metrics_on', 'raw')} |")
    lines.append("")
    id_sets = [set(runs[n]["ids"]) for n in names if runs[n]["ids"]]
    if len(id_sets) == len(names) and any(s != id_sets[0] for s in id_sets):
        lines += ["**Warning: the runs were not evaluated on the same examples.** Compare with care.", ""]
    if len({m["split"] for m in ms}) > 1 or len({m.get("tag") for m in ms}) > 1:
        lines += ["Note: the runs differ in split or decoding setting (see the table above).", ""]

    lines += table("Text metrics (renamed code)", names, [m["metrics"] for m in ms], TEXT_KEYS,
                   "BLEU / chrF / exact match on code with IDs renamed to n0, n1, ... (architecture §6). "
                   "Validity and type accuracy are the raw predictions'.")
    lines += table("Renaming", names, [m.get("rename") for m in ms], RENAME_KEYS,
                   "Share of predictions renamed; the rest are scored as written (mostly invalid code).")
    if judge:
        jnames = [n for n in ["reference", *names] if n in judge]
        lines += table("Blind judge (v2), all diagrams", jnames, [judge[n] for n in jnames], JUDGE_KEYS,
                       "Scores 1-5. Cells are `" + " / ".join(jnames) + "`. The judge never sees the reference "
                       "and can't tell the runs apart.")
        if all("valid_only" in judge[n] for n in jnames):
            lines += table("Blind judge (v2), valid diagrams only", jnames,
                           [judge[n]["valid_only"] for n in jnames], JUDGE_KEYS,
                           "Cells are `" + " / ".join(jnames) + "`.")
    health = [(n, m["pipeline"]) for n, m in zip(names, ms) if m.get("pipeline")]
    for n, h in health:
        lines += table(f"Pipeline health: {n}", [n], [h], HEALTH_KEYS,
                       "Part 1's predicted type vs. the gold type, and graphs the renderer had to cut (over "
                       "part2.max_graph_len) or couldn't read (rendered as empty code). All stay in the scores.")
    lines += table("Appendix: text metrics on raw code", names, [m.get("metrics_raw") or m["metrics"] for m in ms],
                   TEXT_KEYS, "Raw prediction vs. raw reference.")
    return "\n".join(lines)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", action="append", required=True, metavar="NAME=EVAL_DIR")
    ap.add_argument("--judge-dir", type=Path, default=None, help="blind_judge.py --out-dir of these runs")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    from scripts.blind_judge import parse_runs

    try:
        dirs = parse_runs(args.run)
    except ValueError as e:
        ap.error(str(e))
    runs = {name: load_run(Path(d)) for name, d in dirs.items()}
    md = comparison_md(runs, load_judge(args.judge_dir, list(runs)))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(md, encoding="utf-8")
    print(md)
    print(f"\nwrote {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
