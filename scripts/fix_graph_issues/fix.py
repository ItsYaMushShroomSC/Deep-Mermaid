"""Dataset v5: fix three code issues that the graph tools (structured PR 3) found in v4.

    python scripts/fix_graph_issues/fix.py --out data/mermaid-v5            # build and check locally
    python scripts/fix_graph_issues/fix.py --out data/mermaid-v5 --upload   # also publish a new revision, tag v5

Only the code (`output`) of the affected rows changes. Rows, prompts and the frozen
`split` column are unchanged. The fixes:

1. gantt `after X` where no task has ID `X` (31 rows). Authors numbered tasks they never
   gave IDs (`Hang flyers :after t2` with only `t1` defined); in every case `X` is the task
   just before. That task gets the ID `X`. A stray word next to a known ID (`after patch remed4`)
   is removed.
2. state `X <<choice>>` without the `state` keyword (12 rows). Mermaid reads it as a state
   named "<<choice>>"; it becomes `state X <<choice>>` (also fork/join). When the shape is on a
   transition's target (`A --> X <<fork>>`), `state X <<fork>>` is declared on the line before.
3. class `Class X` with a capital C (2 rows). Mermaid accepts it but finds no classes; it
   becomes `class X`.

Every changed diagram must pass the validator and extract a graph without the issue, or the
script stops. Changed rows get `fix_method = "rules"` (if they were `orig`) and keep their
previous code in `original_output`. Each change is listed in `graph_issue_fixes.jsonl`.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from deep_mermaid.eval.mermaid_validity import validate_mermaid  # noqa: E402
from deep_mermaid.graph.extract import extract_graphs, split_task_data  # noqa: E402

REPO = "Deep-Mermaid-SCJ/MermaidDatasetFixed"
BASE_REVISION = "3de5c9c76ec5b4b01b8a2b20833ad89ff137226c"  # tag v4
FIXES_FILE = "graph_issue_fixes.jsonl"

_KEYWORDS = ("title", "dateformat", "section", "excludes", "includes", "axisformat", "todaymarker",
             "tickinterval", "weekday", "%%", "gantt")
_TASK = re.compile(r"^(\s*)([^:\n]+?)(\s*):(.*)$")


def _task_lines(lines: list[str]) -> list[int]:
    return [k for k, ln in enumerate(lines)
            if _TASK.match(ln) and not ln.strip().lower().startswith(_KEYWORDS)]


def _with_id(data: str, tid: str) -> str:
    """Insert an ID after a task's tags: `done, 2024-01-01, 3d` -> `done, t2, 2024-01-01, 3d`."""
    pieces = data.split(",")
    k = 0
    while k < len(pieces) and pieces[k].strip() in ("done", "active", "crit", "milestone", "vert"):
        k += 1
    lead = re.match(r"\s*", pieces[k] if k < len(pieces) else "").group(0) if k == 0 else " "
    pieces.insert(k, lead + tid)
    if k == 0:
        pieces[1] = " " + pieces[1].lstrip()
    return ",".join(pieces)


def fix_gantt(code: str) -> tuple[str, int]:
    lines = code.split("\n")
    changed = 0
    for _ in range(50):  # one fix per pass; references can chain
        tasks = _task_lines(lines)
        data = {k: _TASK.match(lines[k]).group(4) for k in tasks}
        ids = {split_task_data(d)["id"] for d in data.values()} - {None}
        todo = next(((pos, k, ref) for pos, k in enumerate(tasks)
                     for ref in split_task_data(data[k])["after"] if ref not in ids), None)
        if todo is None:
            break
        pos, k, ref = todo
        d = split_task_data(data[k])
        prev = tasks[pos - 1] if pos > 0 else None
        pd_ = split_task_data(data[prev]) if prev is not None else None
        if pd_ is not None and pd_["id"] is None and pd_["end"] is not None and (pd_["start"] or pd_["after"]):
            m = _TASK.match(lines[prev])  # give the task just before the ID it is referred to by
            lines[prev] = f"{m.group(1)}{m.group(2)}{m.group(3)}:{_with_id(m.group(4), ref)}"
        elif any(r in ids for r in d["after"]) or (pd_ and pd_["id"]):
            # a stray word next to a known ID, or the task before already has an ID: point at that
            repl = "" if any(r in ids for r in d["after"]) else pd_["id"]
            m = _TASK.match(lines[k])
            new = re.sub(rf"(?<=after )(.*?)\b{re.escape(ref)}\b ?", lambda x: x.group(1) + repl + (" " if repl else ""),
                         m.group(4), count=1)
            lines[k] = f"{m.group(1)}{m.group(2)}{m.group(3)}:{re.sub(r'after +,', 'after ,', new).replace('  ', ' ')}"
        else:
            raise ValueError(f"can't resolve `after {ref}`")
        changed += 1
    return "\n".join(lines), changed


_BARE_SHAPE = re.compile(r"^(\s*)(?!state\b)([A-Za-z_][\w-]*)\s+<<(choice|fork|join)>>\s*$", re.MULTILINE)
# `A --> ForkPush <<fork>>`: the shape written on a transition's target
_TARGET_SHAPE = re.compile(r"^(\s*)(.*-->\s*)([A-Za-z_][\w-]*)\s+<<(choice|fork|join)>>\s*$", re.MULTILINE)
_CAPITAL_CLASS = re.compile(r"^(\s*)Class(\s+)", re.MULTILINE)


def fix_state(code: str) -> tuple[str, int]:
    code, a = _BARE_SHAPE.subn(r"\1state \2 <<\3>>", code)
    code, b = _TARGET_SHAPE.subn(r"\1state \3 <<\4>>\n\1\2\3", code)  # declare it, then the transition
    return code, a + b


def fix_class(code: str) -> tuple[str, int]:
    return _CAPITAL_CLASS.subn(r"\1class\2", code)


FIXERS = {"gantt": fix_gantt, "stateDiagram": fix_state, "classDiagram": fix_class}
ISSUE = {  # the issue each fix removes, as the graph extractor reports it
    "gantt": lambda r: r.dropped.get("unknown_after", 0) > 0,
    "stateDiagram": lambda r: r.dropped.get("bare_shape_syntax", 0) > 0,
    "classDiagram": lambda r: not r.graph.entities,
}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="data/mermaid-v5")
    ap.add_argument("--upload", action="store_true", help="publish to HF as a new revision and tag it v5")
    args = ap.parse_args()

    import pyarrow as pa
    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download

    table = pq.read_table(hf_hub_download(REPO, "train.parquet", repo_type="dataset", revision=BASE_REVISION))
    df = table.to_pandas()

    # Only rows the extractor flags are touched: a fixer must never change a healthy row.
    cand = df.index[df["diagram_type"].isin(list(FIXERS))].tolist()
    before = extract_graphs([df.at[i, "output"] for i in cand])
    flagged = [i for i, r in zip(cand, before) if r.graph is not None and ISSUE[df.at[i, "diagram_type"]](r)]
    fixed = {}
    for i in flagged:
        new, n = FIXERS[df.at[i, "diagram_type"]](df.at[i, "output"])
        if n == 0 or new == df.at[i, "output"]:
            sys.exit(f"row {i} ({df.at[i, 'diagram_type']}): no fix applied")
        fixed[i] = new

    valid = validate_mermaid(list(fixed.values()))
    after = extract_graphs(list(fixed.values()))
    problems = [(i, v.error or "still has the issue") for i, v, r in zip(fixed, valid, after)
                if not v.valid or r.graph is None or ISSUE[df.at[i, "diagram_type"]](r)]
    if problems:
        sys.exit(f"{len(problems)} fixes failed the checks: {problems[:5]}")

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    log = []
    for i, new in fixed.items():
        log.append({"split": df.at[i, "split"], "source": df.at[i, "source"], "source_id": df.at[i, "source_id"],
                    "diagram_type": df.at[i, "diagram_type"], "before": df.at[i, "output"], "after": new})
        if df.at[i, "fix_method"] == "orig":
            df.at[i, "fix_method"] = "rules"
        if not isinstance(df.at[i, "original_output"], str) or not df.at[i, "original_output"]:
            df.at[i, "original_output"] = df.at[i, "output"]
        df.at[i, "output"] = new
    pq.write_table(pa.Table.from_pandas(df, schema=table.schema, preserve_index=False), out / "train.parquet")
    df.to_csv(out / "train.csv", index=False, encoding="utf-8-sig")
    (out / FIXES_FILE).write_text("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in log), encoding="utf-8")

    counts = {}
    for x in log:
        counts.setdefault(x["diagram_type"], {}).setdefault(x["split"], 0)
        counts[x["diagram_type"]][x["split"]] += 1
    print(f"fixed {len(log)} rows (all pass the validator and extract without the issue): {counts}")
    print(f"wrote {out / 'train.parquet'}, train.csv, {FIXES_FILE}")

    if args.upload:
        from huggingface_hub import HfApi
        api = HfApi()
        msg = (f"v5: fix {len(log)} diagrams flagged by the graph tools (gantt `after` to undefined IDs, "
               "state `X <<choice>>` without `state`, class `Class X`); rows and split unchanged")
        info = api.upload_folder(repo_id=REPO, repo_type="dataset", folder_path=str(out), commit_message=msg,
                                 allow_patterns=["train.parquet", FIXES_FILE], parent_commit=BASE_REVISION)
        sha = info.oid
        api.create_tag(REPO, repo_type="dataset", tag="v5", revision=sha)
        print(f"published {REPO} @ {sha} (tag v5)")


if __name__ == "__main__":
    main()
