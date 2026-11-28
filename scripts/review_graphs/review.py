"""Description review on a sample (structured PR 4c, plan 004 Part B).

Claude (Sonnet 5.5, Batch API) compares each sampled row's description with `render(graph)`,
the diagram as Mermaid parsed it, and flags mismatches as `minor` or `major`. A person then
checks the flags, and confirmed `major` rows in train/val are dropped (v9). Test is never changed.

    python scripts/review_graphs/review.py sample                 # 150 rows per type -> sample.jsonl
    python scripts/review_graphs/review.py run [--dry-run 10]     # Claude reviews (API) -> reviews.jsonl
    python scripts/review_graphs/review.py chunks                 #   or: one file per type for Claude Code agents
    python scripts/review_graphs/review.py import                 #   ... and check their answers -> reviews.jsonl
    python scripts/review_graphs/review.py sheet                  # flags to check -> check_sheet.csv
    #   ... a person fills `real` (yes/no) in check_sheet.csv ...
    python scripts/review_graphs/review.py report                 # -> docs/results/description_review.md
    python scripts/review_graphs/review.py apply [--upload]       # drop confirmed majors -> v9

Everything is written to --dir (default outputs/review_graphs).
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import random
import sys
from collections import Counter, defaultdict
from dataclasses import replace
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from deep_mermaid.eval.review_prompt import (  # noqa: E402
    OUTPUT_SCHEMA, REVIEW_VERSION, SYSTEM_PROMPT, ReviewResult, build_user_prompt,
)

REPO = "Deep-Mermaid-SCJ/MermaidDatasetFixed"
BASE_REVISION = "a5a542cbce35842f180caed6cb9dae345fa650a6"  # tag v8
PER_TYPE, MIN_PER_SPLIT, SEED = 150, 10, 0
N_MINOR_TO_CHECK = 25
MODEL, EFFORT = "claude-sonnet-5-5", "medium"
SPLITS = ("train", "val", "test")


# --------------------------------------------------------------------------- sample

def allocate(sizes: dict[str, int], total: int = PER_TYPE, minimum: int = MIN_PER_SPLIT) -> dict[str, int]:
    """Rows to sample from each split: proportional to its size (largest remainders), then any split
    below `minimum` is raised to it (or to all its rows), taking the rows from the largest split."""
    n = sum(sizes.values())
    total = min(total, n)
    want = {s: total * sizes[s] / n for s in sizes}
    alloc = {s: math.floor(want[s]) for s in sizes}
    for s in sorted(sizes, key=lambda s: want[s] - alloc[s], reverse=True)[:total - sum(alloc.values())]:
        alloc[s] += 1
    for s in sizes:
        need = min(minimum, sizes[s]) - alloc[s]
        while need > 0:
            donor = max((d for d in sizes if d != s and alloc[d] > min(minimum, sizes[d])), key=lambda d: alloc[d],
                        default=None)
            if donor is None:
                break
            alloc[donor] -= 1
            alloc[s] += 1
            need -= 1
    return alloc


def draw_sample(rows: list[dict], seed: int = SEED) -> list[dict]:
    """Stratified by type and split; `rows` need `row`, `diagram_type` and `split`."""
    groups: dict[tuple[str, str], list[dict]] = defaultdict(list)
    for r in rows:
        groups[(r["diagram_type"], r["split"])].append(r)
    out = []
    for t in sorted({r["diagram_type"] for r in rows}):
        sizes = {s: len(groups[(t, s)]) for s in SPLITS}
        for s, k in allocate(sizes).items():
            pool = sorted(groups[(t, s)], key=lambda r: r["row"])
            out += random.Random(f"{seed}:{t}:{s}").sample(pool, k)
    return out


def load_v8():
    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download
    table = pq.read_table(hf_hub_download(REPO, "train.parquet", repo_type="dataset", revision=BASE_REVISION))
    return table, table.to_pandas()


def cmd_sample(args) -> None:
    from deep_mermaid.graph import Graph, render
    _, df = load_v8()
    rows = [{"row": i, "diagram_type": t, "split": s} for i, (t, s) in enumerate(zip(df["diagram_type"], df["split"]))]
    picked = draw_sample(rows)
    out = []
    for p in picked:
        r = df.iloc[p["row"]]
        out.append({"id": f"v8:{p['row']}", "row": p["row"], "diagram_type": r["diagram_type"], "split": r["split"],
                    "source": r["source"], "source_id": r["source_id"], "text": r["prompt"],
                    "diagram": render(Graph.from_json(r["graph"]))})
    path = args.dir / "sample.jsonl"
    path.write_text("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in out), encoding="utf-8")
    print(f"{len(out)} rows -> {path}")
    print(dict(sorted(Counter((x["diagram_type"], x["split"]) for x in out).items())))


# --------------------------------------------------------------------------- run

def review_task():
    from deep_mermaid.eval.judge import JudgeTask
    return JudgeTask(version=REVIEW_VERSION, system=SYSTEM_PROMPT,
                     user_prompt=lambda rec: build_user_prompt(rec["text"], rec["diagram_type"], rec["pred"]),
                     schema=OUTPUT_SCHEMA, result_model=ReviewResult)


def cmd_run(args) -> None:
    from deep_mermaid.config import JudgeConfig
    from deep_mermaid.eval.judge import ClaudeJudge, fmt_usd
    sample = [json.loads(ln) for ln in (args.dir / "sample.jsonl").read_text(encoding="utf-8").splitlines()]
    records = [{"id": x["id"], "text": x["text"], "ref": "", "pred": x["diagram"], "diagram_type": x["diagram_type"]}
               for x in sample]
    if args.dry_run:
        records = records[::max(1, len(records) // args.dry_run)][:args.dry_run]
    cfg = replace(JudgeConfig(), model=MODEL, effort=EFFORT, mode="sync" if args.dry_run else "batch",
                  cache_dir=str(args.dir / "cache"))
    judge = ClaudeJudge(cfg, task=review_task())
    est = judge.estimate_cost(records)
    print(est.describe())
    if not args.dry_run and est.high_usd is not None and est.high_usd > args.max_usd and not args.yes:
        sys.exit(f"projected up to {fmt_usd(est.high_usd)} > --max-usd {args.max_usd}; re-run with --yes")
    results = judge.judge(records)
    spent = judge.actual_cost_usd()
    out_tokens = [j.usage.get("output_tokens", 0) for j in results if j.usage]
    print(f"spent this run: {fmt_usd(spent or 0)}; output tokens per review: "
          f"{sum(out_tokens) / max(1, len(out_tokens)):.0f}")
    by_id = {x["id"]: x for x in sample}
    lines = []
    for j in results:
        x = by_id[j.id]
        lines.append({**{k: x[k] for k in ("id", "row", "diagram_type", "split")},
                      "match": j.scores.match if j.scores else None,
                      "issues": [i.model_dump() for i in j.scores.issues] if j.scores else None, "error": j.error})
    name = "reviews_dry_run.jsonl" if args.dry_run else "reviews.jsonl"
    (args.dir / name).write_text("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in lines), encoding="utf-8")
    print(f"{dict(Counter(x['match'] or x['error'] for x in lines))} -> {args.dir / name}")


# --------------------------------------------------------------------------- agents (no API)
# The review can also be done by Claude Code agents, one per type, each reading chunks/<type>.jsonl and
# writing agent_out/<type>.jsonl with the same rubric (SYSTEM_PROMPT) and schema. `import` checks them.

def cmd_chunks(args) -> None:
    sample = [json.loads(ln) for ln in (args.dir / "sample.jsonl").read_text(encoding="utf-8").splitlines()]
    (args.dir / "chunks").mkdir(exist_ok=True)
    by = defaultdict(list)
    for x in sample:
        by[x["diagram_type"]].append({"id": x["id"], "diagram_type": x["diagram_type"], "description": x["text"],
                                      "diagram": x["diagram"]})
    for t, rows in by.items():
        (args.dir / "chunks" / f"{t}.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows),
                                                       encoding="utf-8")
    print(f"{len(by)} files in {args.dir / 'chunks'}; each agent writes agent_out/<type>.jsonl, one line per row:")
    print('  {"id": ..., "issues": [{"kind": "missing|extra|wrong", "what": ...}], "match": "yes|minor|major"}')


def import_agent_reviews(sample: list[dict], answers: dict[str, list[str]]) -> tuple[list[dict], list[str]]:
    """Check agent answers ({type: lines}) against the sample and the schema. Returns (reviews, problems)."""
    want = defaultdict(list)
    for x in sample:
        want[x["diagram_type"]].append(x)
    reviews, problems = [], []
    for t, rows in sorted(want.items()):
        lines = [ln for ln in answers.get(t, []) if ln.strip()]
        got = {}
        for k, ln in enumerate(lines):
            try:
                obj = json.loads(ln)
                rid = obj.pop("id")
                got[rid] = ReviewResult.model_validate(obj)
            except Exception as e:  # noqa: BLE001 -- any malformed line is reported, not fatal
                problems.append(f"{t} line {k + 1}: {type(e).__name__}: {str(e)[:80]}")
        for x in rows:
            res = got.get(x["id"])
            if res is None:
                problems.append(f"{t}: no valid answer for {x['id']}")
            reviews.append({**{k: x[k] for k in ("id", "row", "diagram_type", "split")},
                            "match": res.match if res else None,
                            "issues": [i.model_dump() for i in res.issues] if res else None,
                            "error": None if res else "missing"})
        extra = set(got) - {x["id"] for x in rows}
        if extra:
            problems.append(f"{t}: {len(extra)} answers for ids not in the sample")
    return reviews, problems


def cmd_import(args) -> None:
    sample = [json.loads(ln) for ln in (args.dir / "sample.jsonl").read_text(encoding="utf-8").splitlines()]
    answers = {p.stem: p.read_text(encoding="utf-8").splitlines() for p in sorted((args.dir / "agent_out").glob("*.jsonl"))}
    reviews, problems = import_agent_reviews(sample, answers)
    for p in problems[:20]:
        print("  problem:", p)
    (args.dir / "reviews.jsonl").write_text("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in reviews),
                                           encoding="utf-8")
    counts = Counter((x["diagram_type"], x["match"] or "missing") for x in reviews)
    for t in sorted({x["diagram_type"] for x in reviews}):
        print(f"  {t:16s}", {m: counts[(t, m)] for m in ("yes", "minor", "major", "missing") if counts[(t, m)]})
    print(f"{len(reviews)} reviews, {len(problems)} problems -> {args.dir / 'reviews.jsonl'}")
    if problems:
        sys.exit("fix or re-run the agents for the rows above before `sheet`")


# --------------------------------------------------------------------------- sheet

SHEET_COLUMNS = ["id", "diagram_type", "split", "claude_match", "claude_issues", "description", "diagram",
                 "real", "notes"]


def pick_for_check(reviews: list[dict], n_minor: int = N_MINOR_TO_CHECK, seed: int = SEED) -> list[dict]:
    """Every `major` flag, plus `n_minor` seeded `minor` flags."""
    major = [r for r in reviews if r["match"] == "major"]
    minor = sorted((r for r in reviews if r["match"] == "minor"), key=lambda r: r["id"])
    return major + random.Random(seed).sample(minor, min(n_minor, len(minor)))


def cmd_sheet(args) -> None:
    reviews = [json.loads(ln) for ln in (args.dir / "reviews.jsonl").read_text(encoding="utf-8").splitlines()]
    sample = {json.loads(ln)["id"]: json.loads(ln) for ln in (args.dir / "sample.jsonl").read_text(encoding="utf-8").splitlines()}
    picked = pick_for_check(reviews)
    path = args.dir / "check_sheet.csv"
    with open(path, "w", newline="", encoding="utf-8-sig") as f:  # utf-8-sig: opens cleanly in Excel
        w = csv.DictWriter(f, SHEET_COLUMNS)
        w.writeheader()
        for r in picked:
            s = sample[r["id"]]
            w.writerow({"id": r["id"], "diagram_type": r["diagram_type"], "split": r["split"],
                        "claude_match": r["match"],
                        "claude_issues": "\n".join(f"[{i['kind']}] {i['what']}" for i in r["issues"] or []),
                        "description": s["text"], "diagram": s["diagram"], "real": "", "notes": ""})
    print(f"{len(picked)} flags ({sum(r['match'] == 'major' for r in picked)} major) -> {path}")
    print("Fill `real` with yes (the row really doesn't match its description) or no, then run `report`.")


# --------------------------------------------------------------------------- report

def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """95% Wilson interval for a proportion k/n."""
    if n == 0:
        return 0.0, 1.0
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return max(0.0, c - h), min(1.0, c + h)


def read_labels(path: Path) -> dict[str, bool]:
    labels = {}
    with open(path, newline="", encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            v = r["real"].strip().lower()
            if v not in ("yes", "no"):
                sys.exit(f"{path}: row {r['id']} has real={r['real']!r}; fill every row with yes or no")
            labels[r["id"]] = v == "yes"
    return labels


def summarize(reviews: list[dict], labels: dict[str, bool]) -> dict:
    """Per type: sample size, flag counts, confirmed majors with a 95% interval; precision per severity."""
    by_type = defaultdict(list)
    for r in reviews:
        by_type[r["diagram_type"]].append(r)
    types = {}
    for t, rs in sorted(by_type.items()):
        n = len(rs)
        conf = sum(1 for r in rs if r["match"] == "major" and labels.get(r["id"]))
        types[t] = {"n": n, "major": sum(r["match"] == "major" for r in rs),
                    "minor": sum(r["match"] == "minor" for r in rs), "errors": sum(r["match"] is None for r in rs),
                    "confirmed_major": conf, "rate": conf / n, "ci": wilson(conf, n)}
    precision = {}
    for sev in ("major", "minor"):
        checked = [labels[r["id"]] for r in reviews if r["match"] == sev and r["id"] in labels]
        precision[sev] = {"checked": len(checked), "real": sum(checked),
                          "precision": sum(checked) / len(checked) if checked else None}
    return {"types": types, "precision": precision}


def format_report(s: dict) -> str:
    pct = lambda x: f"{100 * x:.1f}%"
    lines = ["# Description review (structured PR 4c)", "",
             f"Claude ({MODEL}, effort {EFFORT}) compared the description of {PER_TYPE} sampled rows per type of dataset "
             "v8 with the diagram Mermaid parsed (`render(graph)`). A person checked every `major` flag and "
             f"{N_MINOR_TO_CHECK} `minor` flags. Plan: [004-dataset-graphs.md](../plans/structured/004-dataset-graphs.md), Part B.", "",
             "| Type | Sampled | Claude: major / minor | Confirmed major | Rate (95% interval) |", "|---|---|---|---|---|"]
    for t, r in s["types"].items():
        lo, hi = r["ci"]
        lines.append(f"| {t} | {r['n']} | {r['major']} / {r['minor']} | {r['confirmed_major']} | "
                     f"{pct(r['rate'])} ({pct(lo)}–{pct(hi)}) |")
    lines += ["", "**Claude's precision** (share of checked flags a person confirmed):", ""]
    for sev, p in s["precision"].items():
        lines.append(f"- `{sev}`: {p['real']} of {p['checked']}" + (f" ({pct(p['precision'])})" if p["precision"] is not None else ""))
    over = [t for t, r in s["types"].items() if r["rate"] > 0.05]
    lines += ["", "**Follow-up rule** (plan step 6): a type whose confirmed `major` rate is above 5% gets a full review "
              "in a separate PR. " + (f"Over 5%: {', '.join(over)}." if over else "No type is over 5%.")]
    return "\n".join(lines) + "\n"


def cmd_report(args) -> None:
    reviews = [json.loads(ln) for ln in (args.dir / "reviews.jsonl").read_text(encoding="utf-8").splitlines()]
    labels = read_labels(args.dir / "check_sheet.csv")
    text = format_report(summarize(reviews, labels))
    out = ROOT / "docs" / "results" / "description_review.md"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(text, encoding="utf-8")
    print(text)
    print(f"wrote {out}")


# --------------------------------------------------------------------------- apply

def rows_to_drop(reviews: list[dict], labels: dict[str, bool]) -> list[dict]:
    """Confirmed `major` rows in train/val. Test rows are never changed."""
    return [r for r in reviews if r["match"] == "major" and labels.get(r["id"]) and r["split"] in ("train", "val")]


def cmd_apply(args) -> None:
    import pyarrow as pa
    import pyarrow.parquet as pq
    reviews = [json.loads(ln) for ln in (args.dir / "reviews.jsonl").read_text(encoding="utf-8").splitlines()]
    labels = read_labels(args.dir / "check_sheet.csv")
    drop = rows_to_drop(reviews, labels)
    table, df = load_v8()
    rows = {r["row"] for r in drop}
    kept = table.filter(pa.array([i not in rows for i in range(len(df))]))
    out = args.dir / "v9"
    out.mkdir(parents=True, exist_ok=True)
    pq.write_table(kept, out / "train.parquet")
    if pq.read_table(out / "train.parquet").num_rows != len(df) - len(rows):
        sys.exit("v9 row count is wrong")
    flags = []
    for r in reviews:
        if r["match"] in ("minor", "major"):
            action = "dropped" if r["row"] in rows else ("kept (test)" if r["split"] == "test" and labels.get(r["id"])
                                                          else "kept")
            flags.append({**r, "checked": r["id"] in labels, "real": labels.get(r["id"]), "action": action})
    (out / "review_flags.jsonl").write_text("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in flags), encoding="utf-8")
    print(f"dropping {len(rows)} confirmed major rows (train/val): {dict(Counter((r['diagram_type'], r['split']) for r in drop))}")
    print(f"v9: {kept.num_rows} rows -> {out}")
    if not rows:
        print("Nothing to drop: no v9 is published (plan step 5).")
        return
    if args.upload:
        from huggingface_hub import HfApi
        api = HfApi()
        head = api.dataset_info(REPO).sha
        lfs = lambda rev: api.get_paths_info(REPO, ["train.parquet"], repo_type="dataset", revision=rev)[0].lfs.sha256
        if lfs(head) != lfs(BASE_REVISION):
            sys.exit(f"train.parquet changed after v8 (head {head}); rebuild from the new data instead")
        sha = api.upload_folder(repo_id=REPO, repo_type="dataset", folder_path=str(out), parent_commit=head,
                                allow_patterns=["train.parquet", "review_flags.jsonl"],
                                commit_message=f"v9: drop {len(rows)} train/val rows whose diagram doesn't match its "
                                               "description (confirmed by a person after a Claude review)").oid
        api.create_tag(REPO, repo_type="dataset", tag="v9", revision=sha)
        print(f"published {REPO} @ {sha} (tag v9)")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dir", type=Path, default=ROOT / "outputs" / "review_graphs")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("sample")
    run = sub.add_parser("run")
    run.add_argument("--dry-run", type=int, default=0, help="review N rows synchronously instead of the batch")
    run.add_argument("--max-usd", type=float, default=5.0, help="projected cost above this needs --yes")
    run.add_argument("--yes", action="store_true")
    sub.add_parser("chunks")
    sub.add_parser("import")
    sub.add_parser("sheet")
    sub.add_parser("report")
    apply = sub.add_parser("apply")
    apply.add_argument("--upload", action="store_true", help="publish v9 to HF")
    args = ap.parse_args()
    args.dir.mkdir(parents=True, exist_ok=True)
    {"sample": cmd_sample, "run": cmd_run, "chunks": cmd_chunks, "import": cmd_import, "sheet": cmd_sheet, "report": cmd_report, "apply": cmd_apply}[args.cmd](args)


if __name__ == "__main__":
    main()
