"""Rebuild the cleaned dataset (Deep-Mermaid-SCJ/MermaidDatasetFixed) from the source.

    python scripts/clean_dataset/build.py --out data/text-to-mermaid-clean [--verify]

Steps (see README.md in this folder):
  1. Validate every source diagram with mermaid.parse(). Valid ones are kept unchanged.
  2. Apply rules.py to the invalid ones and validate again.
  3. Still invalid: use the recorded LLM fix (fix_method == "llm") from the published
     cleaned dataset. LLM output isn't reproducible, so it's read back, not regenerated.
  4. Drop anything else, and every still-invalid diagram whose prompt asks for a use-case
     diagram (Mermaid has no such type). Re-validate all kept rows.

--verify compares the rebuilt rows with the published dataset and fails on any difference.
Needs `npm ci` in tools/mermaid_validator and access to both HF datasets.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from datasets import Dataset, load_dataset  # noqa: E402

from deep_mermaid.data.diagram_types import infer_diagram_type  # noqa: E402
from deep_mermaid.eval.mermaid_validity import validate_mermaid  # noqa: E402
from rules import apply_rules, tidy_er_labels  # noqa: E402

SOURCE = ("Celiadraw/text-to-mermaid", "ad67c9eda53c5d95c5968fe1b10995e23f42fa67")
CLEANED = ("Deep-Mermaid-SCJ/MermaidDatasetFixed", "46b029cf6ee9473aaadea9c1b81a206fd7a4041b")  # LLM fixes are read from here
COLUMNS = ["prompt", "output", "diagram_type", "fix_method", "original_output", "source_row"]


def is_use_case(prompt: str) -> bool:
    p = prompt.lower()
    return "use case" in p or "use-case" in p


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="data/text-to-mermaid-clean")
    ap.add_argument("--verify", action="store_true", help="fail unless identical to the published dataset")
    args = ap.parse_args()

    src = load_dataset(SOURCE[0], split="train", revision=SOURCE[1])
    published = load_dataset(CLEANED[0], split="train", revision=CLEANED[1])
    llm_fixes = {r["source_row"]: r["output"] for r in published if r["fix_method"] == "llm"}

    prompts, codes = src["prompt"], src["output"]
    print(f"validating {len(codes)} source diagrams ...")
    valid = [v.valid for v in validate_mermaid(codes)]
    bad = [i for i, ok in enumerate(valid) if not ok]
    ruled = {i: apply_rules(codes[i]) for i in bad}
    ruled_ok = dict(zip(bad, (v.valid for v in validate_mermaid([ruled[i] for i in bad]))))

    kept, dropped = [], []
    for i, (prompt, code) in enumerate(zip(prompts, codes)):
        if valid[i]:
            out, method = code, "orig"
        elif ruled_ok[i]:
            out, method = ruled[i], "rules"
        elif i in llm_fixes and not is_use_case(prompt):
            out, method = llm_fixes[i], "llm"
            if infer_diagram_type(out) == "erDiagram":
                out = tidy_er_labels(out)  # some recorded fixes kept an old rules bug: `: " logs"`
        else:
            reason = ("use_case_prompt" if is_use_case(prompt)
                      else "not_mermaid" if infer_diagram_type(code).startswith("other:") else "unfixed")
            dropped.append({"source_row": i, "prompt": prompt, "original_output": code, "reason": reason})
            continue
        kept.append({"prompt": prompt, "output": out, "diagram_type": infer_diagram_type(out),
                     "fix_method": method, "original_output": code, "source_row": i})

    final_ok = validate_mermaid([r["output"] for r in kept])
    still_bad = [r["source_row"] for r, v in zip(kept, final_ok) if not v.valid]
    if still_bad:
        sys.exit(f"{len(still_bad)} kept rows do not parse, e.g. source rows {still_bad[:5]}")

    print(f"kept {len(kept)}, dropped {len(dropped)} {dict(Counter(d['reason'] for d in dropped))}")
    print("fix_method:", dict(Counter(r["fix_method"] for r in kept)))
    print("diagram_type:", dict(Counter(r["diagram_type"] for r in kept).most_common()))

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    Dataset.from_list(kept).select_columns(COLUMNS).to_parquet(out / "train.parquet")
    with open(out / "dropped.jsonl", "w") as f:
        for d in dropped:
            f.write(json.dumps(d) + "\n")
    print(f"wrote {out}/train.parquet and {out}/dropped.jsonl")

    if args.verify:
        ref = sorted(published.select_columns(COLUMNS).to_list(), key=lambda r: r["source_row"])
        if ref != kept:
            n = sum(a != b for a, b in zip(ref, kept)) + abs(len(ref) - len(kept))
            sys.exit(f"verify FAILED: {n} rows differ from {CLEANED[0]}@{CLEANED[1][:7]}")
        print(f"verify OK: identical to {CLEANED[0]}@{CLEANED[1][:7]}")


if __name__ == "__main__":
    main()
