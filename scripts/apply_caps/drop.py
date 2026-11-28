"""Dataset v6: drop the rows that break Part 1's caps (structured PR 3b).

    python scripts/apply_caps/drop.py --out data/mermaid-v6            # build and check locally
    python scripts/apply_caps/drop.py --out data/mermaid-v6 --upload   # also publish a new revision, tag v6

A row is dropped, from every split, when its graph has more than 48 entities, a
label over 16 Qwen tokens or a free-text attr over 64 (deep_mermaid/graph/caps.py).
Nothing else changes: the remaining rows, their code and the frozen `split` column
are exactly as in v5. Each dropped row is listed in `dropped_over_caps.jsonl`.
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

REPO = "Deep-Mermaid-SCJ/MermaidDatasetFixed"
BASE_REVISION = "9f59c6a1efc6edc368eaf1591a63d7b46cf52b83"  # tag v5
DROPS_FILE = "dropped_over_caps.jsonl"
EXPECTED = 44  # measured on v5 (plan 003b); any other count means the extractor or caps changed


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="data/mermaid-v6")
    ap.add_argument("--upload", action="store_true", help="publish to HF as a new revision and tag it v6")
    args = ap.parse_args()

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

    results = extract_graphs(df["output"].tolist())
    failed = [i for i, r in enumerate(results) if r.graph is None]
    if failed:
        sys.exit(f"{len(failed)} rows have no graph (e.g. row {failed[0]}: {results[failed[0]].error})")
    reasons = {i: why for i, r in enumerate(results) if (why := over_caps(r.graph, n_tokens))}
    if len(reasons) != EXPECTED:
        sys.exit(f"expected {EXPECTED} rows over the caps, found {len(reasons)}")

    kept = df.drop(index=list(reasons)).reset_index(drop=True)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    log = [{"split": df.at[i, "split"], "source": df.at[i, "source"], "source_id": df.at[i, "source_id"],
            "diagram_type": df.at[i, "diagram_type"], "n_entities": len(results[i].graph.entities),
            "over": why, "prompt": df.at[i, "prompt"], "output": df.at[i, "output"]} for i, why in reasons.items()]
    pq.write_table(pa.Table.from_pandas(kept, schema=table.schema, preserve_index=False), out / "train.parquet")
    kept.to_csv(out / "train.csv", index=False, encoding="utf-8-sig")

    # Check: the written file is v5 minus exactly these rows, every other row (code, split) byte-identical.
    back = pq.read_table(out / "train.parquet")
    if back.schema != table.schema:
        sys.exit("v6 schema differs from v5")
    keep_mask = pa.array([i not in reasons for i in range(len(df))])
    if not back.equals(table.filter(keep_mask)):
        sys.exit("v6 rows differ from v5 minus the dropped rows")
    (out / DROPS_FILE).write_text("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in log), encoding="utf-8")

    by = Counter((x["diagram_type"], x["split"]) for x in log)
    print(f"dropped {len(log)} of {len(df)} rows: {dict(sorted(by.items()))}")
    print("caps broken:", dict(Counter(c for x in log for c in x["over"])))
    print("v6 split sizes:", dict(Counter(kept["split"])))
    print(f"wrote {out / 'train.parquet'}, train.csv, {DROPS_FILE}")

    if args.upload:
        from huggingface_hub import HfApi
        api = HfApi()
        # Commits after v5 may only touch other files (e.g. the card): train.parquet must still be v5's.
        head = api.dataset_info(REPO).sha
        lfs = lambda rev: api.get_paths_info(REPO, ["train.parquet"], repo_type="dataset", revision=rev)[0].lfs.sha256
        if lfs(head) != lfs(BASE_REVISION):
            sys.exit(f"train.parquet changed after v5 (head {head}); rebuild from the new data instead")
        msg = (f"v6: drop {len(log)} rows over Part 1's caps (>48 entities, label >16 or free-text attr >64 "
               "Qwen tokens); other rows and split unchanged")
        info = api.upload_folder(repo_id=REPO, repo_type="dataset", folder_path=str(out), commit_message=msg,
                                 allow_patterns=["train.parquet", DROPS_FILE], parent_commit=head)
        api.create_tag(REPO, repo_type="dataset", tag="v6", revision=info.oid)
        print(f"published {REPO} @ {info.oid} (tag v6)")


if __name__ == "__main__":
    main()
