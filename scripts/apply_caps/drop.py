"""Drop the rows that break Part 1's caps: dataset v6 (structured PR 3b) and v10 (PR 5c).

    python scripts/apply_caps/drop.py --version v10 --out data/mermaid-v10            # build and check locally
    python scripts/apply_caps/drop.py --version v10 --out data/mermaid-v10 --upload   # also publish, tag v10
    python scripts/apply_caps/drop.py --version v6 --out data/mermaid-v6              # rebuild v6 from v5

A row is dropped, from every split, when its graph has more than 48 entities, a
label over 16 Qwen tokens or a free-text attr over 64 (deep_mermaid/graph/caps.py).
Nothing else changes: the remaining rows, all their columns and the frozen `split`
column are exactly as in the base version. Each dropped row is listed in the drops file.
v7+ bases have a `graph` column, which is used as is; older bases are extracted.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from deep_mermaid.graph.caps import over_caps  # noqa: E402
from deep_mermaid.graph.extract import extract_graphs  # noqa: E402
from deep_mermaid.graph.schema import Graph  # noqa: E402

REPO = "Deep-Mermaid-SCJ/MermaidDatasetFixed"
# expected: rows over the caps, measured on the base; any other count means the data, extractor or caps changed
VERSIONS = {
    "v6": {"base": "9f59c6a1efc6edc368eaf1591a63d7b46cf52b83", "base_tag": "v5", "expected": 44,
           "drops": "dropped_over_caps.jsonl"},
    # v8's rule fixes made 2 class `members` blocks longer than 64 tokens (66, 70); both train
    "v10": {"base": "47dd93ef8bffe1a4cd0216a8420f74e8c42c4607", "base_tag": "v9", "expected": 2,
            "drops": "dropped_over_caps_v10.jsonl"},
}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--version", choices=sorted(VERSIONS), required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--upload", action="store_true", help="publish to HF as a new revision, tagged --version")
    args = ap.parse_args()
    v = VERSIONS[args.version]
    BASE_REVISION, EXPECTED, DROPS_FILE, base_tag = v["base"], v["expected"], v["drops"], v["base_tag"]

    import pyarrow as pa
    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download
    from transformers import AutoTokenizer

    from deep_mermaid.config import ModelConfig

    table = pq.read_table(hf_hub_download(REPO, "train.parquet", repo_type="dataset", revision=BASE_REVISION))
    df = table.to_pandas()
    tok = AutoTokenizer.from_pretrained(ModelConfig().encoder_name)
    cache: dict[str, int] = {}

    def n_tokens(s: str) -> int:
        if s not in cache:
            cache[s] = len(tok(s, add_special_tokens=False)["input_ids"])
        return cache[s]

    if "graph" in df.columns:  # v7+: the stored gold graphs (what Part 1 trains on)
        empty = [i for i, g in enumerate(df["graph"]) if not g]
        if empty:
            sys.exit(f"{len(empty)} rows have an empty graph (e.g. row {empty[0]})")
        graphs = [Graph.from_json(g) for g in df["graph"]]
    else:
        results = extract_graphs(df["output"].tolist())
        failed = [i for i, r in enumerate(results) if r.graph is None]
        if failed:
            sys.exit(f"{len(failed)} rows have no graph (e.g. row {failed[0]}: {results[failed[0]].error})")
        graphs = [r.graph for r in results]
    reasons = {i: why for i, g in enumerate(graphs) if (why := over_caps(g, n_tokens))}
    if len(reasons) != EXPECTED:
        sys.exit(f"expected {EXPECTED} rows over the caps, found {len(reasons)}")

    kept = df.drop(index=list(reasons)).reset_index(drop=True)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    log = [{"split": df.at[i, "split"], "source": df.at[i, "source"], "source_id": df.at[i, "source_id"],
            "diagram_type": df.at[i, "diagram_type"], "n_entities": len(graphs[i].entities),
            "over": why, "prompt": df.at[i, "prompt"], "output": df.at[i, "output"]} for i, why in reasons.items()]
    pq.write_table(pa.Table.from_pandas(kept, schema=table.schema, preserve_index=False), out / "train.parquet")
    kept.to_csv(out / "train.csv", index=False, encoding="utf-8-sig")

    # Check: the written file is the base minus exactly these rows, every other row byte-identical.
    back = pq.read_table(out / "train.parquet")
    if back.schema != table.schema:
        sys.exit(f"{args.version} schema differs from {base_tag}")
    keep_mask = pa.array([i not in reasons for i in range(len(df))])
    if not back.equals(table.filter(keep_mask)):
        sys.exit(f"{args.version} rows differ from {base_tag} minus the dropped rows")
    (out / DROPS_FILE).write_text("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in log), encoding="utf-8")

    by = Counter((x["diagram_type"], x["split"]) for x in log)
    print(f"dropped {len(log)} of {len(df)} rows: {dict(sorted(by.items()))}")
    print("caps broken:", dict(Counter(c for x in log for c in x["over"])))
    print(f"{args.version} split sizes:", dict(Counter(kept["split"])))
    print(f"wrote {out / 'train.parquet'}, train.csv, {DROPS_FILE}")

    if args.upload:
        from huggingface_hub import HfApi
        api = HfApi()
        # Commits after the base may only touch other files (e.g. the card): train.parquet must be the base's.
        head = api.dataset_info(REPO).sha
        lfs = lambda rev: api.get_paths_info(REPO, ["train.parquet"], repo_type="dataset", revision=rev)[0].lfs.sha256
        if lfs(head) != lfs(BASE_REVISION):
            sys.exit(f"train.parquet changed after {base_tag} (head {head}); rebuild from the new data instead")
        msg = (f"{args.version}: drop {len(log)} rows over Part 1's caps (>48 entities, label >16 or free-text "
               "attr >64 Qwen tokens); other rows and split unchanged")
        info = api.upload_folder(repo_id=REPO, repo_type="dataset", folder_path=str(out), commit_message=msg,
                                 allow_patterns=["train.parquet", DROPS_FILE], parent_commit=head)
        api.create_tag(REPO, repo_type="dataset", tag=args.version, revision=info.oid)
        print(f"published {REPO} @ {info.oid} (tag {args.version})")


if __name__ == "__main__":
    main()
