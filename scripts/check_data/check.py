"""Report diagrams that Mermaid reads differently from what the author meant (deep_mermaid/graph/checks.py).

    python scripts/check_data/check.py                        # the revision pinned in configs/baseline.yaml
    python scripts/check_data/check.py --revision v8 --strict # exit 1 if any row has an issue
    python scripts/check_data/check.py --parquet data/mermaid-v8/train.parquet

Prints rows per issue, type and split, and writes every hit (row, issue, lines involved,
lost words) to <out>/issues.jsonl. Also reports `over_caps`: rows whose graph breaks a
Part 1 cap (deep_mermaid/graph/caps.py), which Part 1 refuses to train on. Run it on
every new dataset version.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from deep_mermaid.graph import extract_graphs  # noqa: E402
from deep_mermaid.graph.caps import over_caps  # noqa: E402
from deep_mermaid.graph.checks import ISSUES, check_row, lost_words  # noqa: E402

REPO = "Deep-Mermaid-SCJ/MermaidDatasetFixed"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    src = ap.add_mutually_exclusive_group()
    src.add_argument("--revision", help="HF revision or tag (default: the one in configs/baseline.yaml)")
    src.add_argument("--parquet", help="a local train.parquet instead")
    ap.add_argument("--out", default="outputs/check_data")
    ap.add_argument("--strict", action="store_true", help="exit 1 if any row has an issue")
    args = ap.parse_args()

    import pandas as pd
    if args.parquet:
        df = pd.read_parquet(args.parquet)
    else:
        from huggingface_hub import hf_hub_download
        rev = args.revision
        if rev is None:
            from deep_mermaid.config import load_config
            rev = load_config(ROOT / "configs" / "baseline.yaml").data.datasets[0].revision
        df = pd.read_parquet(hf_hub_download(REPO, "train.parquet", repo_type="dataset", revision=rev))

    codes, types = df["output"].tolist(), df["diagram_type"].tolist()
    results = extract_graphs(codes)
    from transformers import AutoTokenizer

    from deep_mermaid.config import ModelConfig
    tok = AutoTokenizer.from_pretrained(ModelConfig().encoder_name)
    n_tokens = lambda s: len(tok(s, add_special_tokens=False)["input_ids"])  # noqa: E731
    hits = []
    for i, (c, t, r) in enumerate(zip(codes, types, results)):
        if r.graph is None:
            hits.append({"row": i, "type": t, "split": df.at[i, "split"], "issue": "no_graph", "detail": r.error})
            continue
        for issue in check_row(c, t, r):
            detail = lost_words(c, t, r) if issue == "lost_words" else None
            hits.append({"row": i, "type": t, "split": df.at[i, "split"], "issue": issue, "detail": detail,
                         "code": c})
        if caps := over_caps(r.graph, n_tokens):
            hits.append({"row": i, "type": t, "split": df.at[i, "split"], "issue": "over_caps", "detail": caps,
                         "code": c})

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "issues.jsonl").write_text("".join(json.dumps(h, ensure_ascii=False) + "\n" for h in hits), encoding="utf-8")
    dup = sum(bool(r.dropped.get("duplicate_relation")) for r in results)
    print(f"{len(df)} rows; {len({h['row'] for h in hits})} with an issue. "
          f"(Accepted limit, not an issue: {dup} rows with two edges between the same pair.)")
    counts = Counter((h["issue"], h["type"], h["split"]) for h in hits)
    for issue in (*ISSUES, "over_caps", "no_graph"):
        rows = {k[1:]: v for k, v in counts.items() if k[0] == issue}
        if rows:
            print(f"  {issue:22s} {sum(rows.values()):5d}  {dict(sorted(rows.items()))}")
    print(f"wrote {out / 'issues.jsonl'}")
    if args.strict and hits:
        sys.exit(1)


if __name__ == "__main__":
    main()
