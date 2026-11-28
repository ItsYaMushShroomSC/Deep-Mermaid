"""Dataset v8: fix diagrams that Mermaid reads differently from what the author meant (structured PR 4b).

    python scripts/fix_data_v8/fix.py --out data/mermaid-v8            # build and check locally
    python scripts/fix_data_v8/fix.py --out data/mermaid-v8 --upload   # also publish a new revision, tag v8

Every row of v7 goes through `deep_mermaid.graph.checks.check_row`. Rows with an issue that a rule
below can fix get new code (in every split, like v5). Rows with any other issue, or whose fix fails a
check, are dropped. The `graph` and `output_renamed` columns of changed rows are rebuilt with
scripts/add_graphs/. Every other row is byte-identical to v7.

Rules (docs/plans/structured/004b-data-checks.md):
- state_semicolon      `[*] --> Green;` -> one statement per line, without `;`
- state_pipe_label     `A -->|Approve| B` -> `A --> B : Approve`
- state_multiword_name `Idle --> Select Product` -> `state "Select Product" as SelectProduct`, declared
                       before its first use, and `SelectProduct` in the transitions
- class_capital_Class  `Class X` -> `class X`
- class_multiword_name `Librarian -- Manage Inventory` -> `ManageInventory`, the name Mermaid already uses
- class_generic_angle  `List<Item>` -> `List~Item~` (Mermaid drops `<Item>` as an HTML tag)
- class_stray_end      a lone `end` line is removed
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))


def _load(name: str, path: Path):
    """Import a script by path under a unique module name (`build` is also scripts/expand_dataset/build.py)."""
    import importlib.util
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


build_columns = _load("add_graphs_build", ROOT / "scripts" / "add_graphs" / "build.py").build_columns

from deep_mermaid.eval.mermaid_validity import validate_mermaid  # noqa: E402
from deep_mermaid.graph.checks import (  # noqa: E402
    CAPITAL_CLASS, CLASS_REL, GENERIC_ANGLE, _multiword, check_row, state_endpoints, top_level_lines,
)
from deep_mermaid.graph.extract import extract_graphs  # noqa: E402

REPO = "Deep-Mermaid-SCJ/MermaidDatasetFixed"
BASE_REVISION = "54dcf4960207b11c0026051f9d27d0fce083cba4"  # tag v7
FIXES_FILE, DROPS_FILE = "data_fixes_v8.jsonl", "dropped_v8.jsonl"


# --- state ---------------------------------------------------------------------------

def fix_state_semicolon(code: str) -> str:
    out = []
    for ln in code.split("\n"):
        indent = re.match(r"\s*", ln).group(0)
        head = re.match(r"(\s*stateDiagram(?:-v2)?)\s+(\S.*)$", ln)
        if head:  # `stateDiagram-v2 [*] --> A; A --> B`: the header gets its own line
            out.append(head.group(1))
            ln, indent = indent + "  " + head.group(2), indent + "  "
        if "-->" in ln:
            stmts, label = (ln.split(":", 1) + [None])[:2] if ":" in ln else (ln, None)
            parts = [p.strip() for p in stmts.split(";")]
            parts = [p for p in parts if p] or [""]
            if label is not None:  # `A --> B : wait; retry` keeps its label; only a trailing `;` goes
                parts[-1] = f"{parts[-1]} :{label.rstrip().rstrip(';').rstrip()}"
        else:
            parts = [ln.rstrip()]
        out += [indent + p for p in parts]
    return "\n".join(x for x in out if x.strip() or not x)


def fix_state_pipe(code: str) -> str:
    def line(ln: str) -> str:
        m = re.match(r"^(\s*)(.+?)\s*-->\s*\|([^|\n]*)\|\s*(.+?)\s*$", ln)
        if not m:
            return ln
        indent, a, label, b = m.groups()
        if ":" in b and label.strip():
            raise ValueError("edge has both a |label| and a : label")
        return f"{indent}{a} --> {b}" + (f" : {label.strip()}" if label.strip() else "")
    return "\n".join(line(ln) for ln in code.split("\n"))


def _state_id(name: str, taken: set[str]) -> str:
    base = "".join(w[:1].upper() + w[1:] for w in re.sub(r"[^\w ]", " ", name).split()) or "State"
    sid, k = base, 2
    while sid in taken:
        sid, k = f"{base}{k}", k + 1
    taken.add(sid)
    return sid


def fix_state_multiword(code: str) -> str:
    lines = code.split("\n")
    names = []
    for ln in lines:
        names += [x for x in state_endpoints(ln) if _multiword(x) and x not in names]
    if any('"' in n for n in names):
        raise ValueError("quote in a state name")
    taken = {w for ln in lines for w in re.findall(r"[A-Za-z_]\w*", ln)}
    ids = {n: _state_id(n, taken) for n in names}
    out, declared = [], set()
    for ln in lines:
        m = re.match(r"^(\s*)(.*?)(\s*-->\s*)(.*?)(\s*(?::.*)?)$", ln)
        ends = state_endpoints(ln)
        if m and ends and any(e in ids for e in ends):
            indent, a, arrow, b, rest = m.groups()
            for n in (a.strip(), b.strip()):
                if n in ids and n not in declared:
                    out.append(f'{indent}state "{n}" as {ids[n]}')
                    declared.add(n)
            a, b = ids.get(a.strip(), a), ids.get(b.strip(), b)
            ln = f"{indent}{a}{arrow}{b}{rest}"
        out.append(ln)
    return "\n".join(out)


# --- class ---------------------------------------------------------------------------

def fix_class_capital(code: str) -> str:
    lines = code.split("\n")
    for i, ln in top_level_lines(code):
        lines[i] = CAPITAL_CLASS.sub(r"\1class\2", ln)
    return "\n".join(lines)


def fix_class_multiword(code: str) -> str:
    lines = code.split("\n")
    names = set()
    for ln in lines:
        m = CLASS_REL.match(ln)
        if m:
            names |= {x.strip() for x in (m.group(2), m.group(4)) if " " in x.strip()}
    out = []
    for ln in lines:
        m = CLASS_REL.match(ln)
        if m:
            indent, a, mid, b, rest = m.groups()
            j = lambda x: x.strip().replace(" ", "") if x.strip() in names else x
            ln = f"{indent}{j(a)}{mid}{j(b)}{rest}"
        else:  # `Inventory System : Update Stock` and `class Inventory System`
            for n in names:
                ln = re.sub(rf"^(\s*(?:class\s+)?){re.escape(n)}(?=\s*(?::|\{{|$))", lambda x: x.group(1) + n.replace(" ", ""), ln)
        out.append(ln)
    return "\n".join(out)


def fix_class_generic(code: str) -> str:
    for _ in range(5):  # nested generics: Map<String, List<Item>>
        new = GENERIC_ANGLE.sub(r"\1~\2~", code)
        if new == code:
            break
        code = new
    return code


def fix_class_stray_end(code: str) -> str:
    return "\n".join(ln for ln in code.split("\n") if ln.strip() != "end")


FIXERS = {  # applied in this order
    "state_semicolon": fix_state_semicolon,
    "state_pipe_label": fix_state_pipe,
    "state_multiword_name": fix_state_multiword,
    "class_capital_Class": fix_class_capital,
    "class_multiword_name": fix_class_multiword,
    "class_generic_angle": fix_class_generic,
    "class_stray_end": fix_class_stray_end,
}


def fix_code(code: str, issues: list[str]) -> str:
    for name, fixer in FIXERS.items():
        if name in issues:
            code = fixer(code)
    return code


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="data/mermaid-v8")
    ap.add_argument("--upload", action="store_true", help="publish to HF as a new revision and tag it v8")
    args = ap.parse_args()

    import pyarrow as pa
    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download

    table = pq.read_table(hf_hub_download(REPO, "train.parquet", repo_type="dataset", revision=BASE_REVISION))
    df = table.to_pandas()
    codes, types = df["output"].tolist(), df["diagram_type"].tolist()
    issues = [check_row(c, t, r) for c, t, r in zip(codes, types, extract_graphs(codes))]

    drop: dict[int, str] = {}
    fixed: dict[int, str] = {}
    for i, iss in enumerate(issues):
        if not iss:
            continue
        # lost_words and punct_duplicate have no rule of their own but can be side effects of one
        # (`|Shipped|` is a pipe label): try the fixes, and the check after them drops what is left.
        unfixable = [x for x in iss if x not in FIXERS and x not in ("lost_words", "punct_duplicate")]
        if unfixable:
            drop[i] = ",".join(unfixable)
            continue
        try:
            fixed[i] = fix_code(codes[i], iss)
        except ValueError as e:
            drop[i] = f"fix failed: {e}"

    # Checks on every fixed diagram: it validates, extracts, and no issue is left (lost_words included).
    keys = list(fixed)
    valid = validate_mermaid([fixed[i] for i in keys])
    again = extract_graphs([fixed[i] for i in keys])
    for i, v, r in zip(keys, valid, again):
        left = check_row(fixed[i], types[i], r) if r.graph is not None else ["no graph"]
        if not v.valid or left:
            drop[i] = f"still {left or v.error} after the fix"
        elif "state_multiword_name" in issues[i]:
            labels = {e.label for e in r.graph.entities}
            missing = {x for ln in codes[i].split("\n") for x in state_endpoints(ln) if _multiword(x)} - labels
            if missing:
                drop[i] = f"state names missing after the fix: {sorted(missing)}"
    fixed = {i: c for i, c in fixed.items() if i not in drop}

    try:
        graph_json, renamed = build_columns(list(fixed.values()))
    except SystemExit:  # find the rows that fail the graph-column checks, drop them, and rebuild
        for i in list(fixed):
            try:
                build_columns([fixed[i]])
            except SystemExit as e:
                drop[i] = f"graph columns: {e}"
                del fixed[i]
        graph_json, renamed = build_columns(list(fixed.values()))
    log = [{"split": df.at[i, "split"], "source": df.at[i, "source"], "source_id": df.at[i, "source_id"],
            "diagram_type": types[i], "issues": issues[i], "before": codes[i], "after": c} for i, c in fixed.items()]
    drops = [{"split": df.at[i, "split"], "source": df.at[i, "source"], "source_id": df.at[i, "source_id"],
              "diagram_type": types[i], "issues": issues[i], "reason": why, "prompt": df.at[i, "prompt"],
              "output": codes[i]} for i, why in drop.items()]

    for (i, new), g, rn in zip(fixed.items(), graph_json, renamed):
        if df.at[i, "fix_method"] == "orig":
            df.at[i, "fix_method"] = "rules"
        if not isinstance(df.at[i, "original_output"], str) or not df.at[i, "original_output"]:
            df.at[i, "original_output"] = codes[i]
        df.at[i, "output"], df.at[i, "graph"], df.at[i, "output_renamed"] = new, g, rn
    kept = df.drop(index=list(drop)).reset_index(drop=True)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    new_table = pa.Table.from_pandas(kept, schema=table.schema, preserve_index=False)
    pq.write_table(new_table, out / "train.parquet")
    # Check: every row that was neither fixed nor dropped is byte-identical to v7.
    untouched = [i for i in range(len(df)) if i not in fixed and i not in drop]
    back = pq.read_table(out / "train.parquet").to_pandas()
    pos = {i: k for k, i in enumerate(i for i in range(len(df)) if i not in drop)}
    orig = table.to_pandas()
    if not back.iloc[[pos[i] for i in untouched]].reset_index(drop=True).equals(orig.iloc[untouched].reset_index(drop=True)):
        sys.exit("rows outside the fixes differ from v7")
    kept.to_csv(out / "train.csv", index=False, encoding="utf-8-sig")
    (out / FIXES_FILE).write_text("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in log), encoding="utf-8")
    (out / DROPS_FILE).write_text("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in drops), encoding="utf-8")

    by_issue = Counter((x, r["split"]) for r in log for x in r["issues"])
    print(f"fixed {len(log)} rows:", dict(sorted(by_issue.items())))
    print(f"dropped {len(drops)} rows:", Counter((r["diagram_type"], r["split"]) for r in drops))
    for r in drops:
        print("   drop:", r["diagram_type"], r["split"], r["reason"])
    print("v8 split sizes:", dict(Counter(kept["split"])))

    if args.upload:
        from huggingface_hub import HfApi
        from huggingface_hub.errors import HfHubHTTPError
        api = HfApi()

        def lfs(rev: str) -> str:
            info = api.get_paths_info(REPO, ["train.parquet"], repo_type="dataset", revision=rev)[0]
            if info.lfs is None:
                sys.exit(f"train.parquet at {rev} is not an LFS file; can't compare it")
            return info.lfs.sha256

        head = api.dataset_info(REPO).sha
        if lfs(head) != lfs(BASE_REVISION):
            sys.exit(f"train.parquet changed after v7 (head {head}); rebuild from the new data instead")
        mine = hashlib.sha256((out / "train.parquet").read_bytes()).hexdigest()
        msg = (f"v8: fix {len(log)} diagrams Mermaid reads differently from what the author meant, "
               f"drop {len(drops)}; other rows unchanged")
        try:
            sha = api.upload_folder(repo_id=REPO, repo_type="dataset", folder_path=str(out), commit_message=msg,
                                    allow_patterns=["train.parquet", FIXES_FILE, DROPS_FILE], parent_commit=head).oid
        except HfHubHTTPError as e:  # a retried upload can get 412 after the first attempt committed
            sha = api.dataset_info(REPO).sha
            if e.response is None or e.response.status_code != 412 or lfs(sha) != mine:
                raise
        api.create_tag(REPO, repo_type="dataset", tag="v8", revision=sha)
        print(f"published {REPO} @ {sha} (tag v8)")


if __name__ == "__main__":
    main()
