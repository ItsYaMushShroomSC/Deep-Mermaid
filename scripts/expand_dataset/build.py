"""Build the full dataset (structured PR 1): our rows + found real data for the 6 non-flowchart types.

    python scripts/expand_dataset/build.py collect          # deterministic: load, label, filter, validate, dedupe
    python scripts/expand_dataset/build.py fix-export       # task file for a Haiku agent: rows rules can't fix
    python scripts/expand_dataset/build.py fix-import       # validate its fixes (repeat export/import up to 3x)
    python scripts/expand_dataset/build.py collect          # re-run so the accepted fixes are used
    python scripts/expand_dataset/build.py rewrite-export   # chunk files for Haiku agents: prompt normalization
    python scripts/expand_dataset/build.py rewrite-import   # check the answers (round 2 = rejected ones + reasons)
    python scripts/expand_dataset/build.py finalize         # cap/fill, leakage check on prompts, write outputs
    python scripts/expand_dataset/build.py finalize --verify --published-revision <sha>

Plan: docs/plans/structured/01-dataset.md. Each stage reads the previous stage's files in --work.
The LLM steps run as Claude Code subagents on Claude Haiku (one per task/chunk file); every answer
is checked here before it is used. Accepted syntax fixes are committed next to this script
(llm_fixes.jsonl), so `collect` reruns without an LLM. Needs `npm ci` in tools/mermaid_validator.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(HERE))
sys.path.append(str(ROOT / "scripts" / "clean_dataset"))  # last: it has its own build.py

from checks import code_vocab as checks_vocab  # noqa: E402
from checks import (ADDED_TYPES, ALL_TYPES, ShingleIndex, code_key, is_dutch, mermaid_type,  # noqa: E402
                    oov_ratio, prompt_type_mismatch, shingles)
from sources import LOADERS, OURS, PRIORITY  # noqa: E402

from deep_mermaid.config import DatasetSpec  # noqa: E402
from deep_mermaid.data.diagram_types import infer_diagram_type  # noqa: E402
from deep_mermaid.data.preprocess import (build_examples, dedupe, example_id, filter_by_type,  # noqa: E402
                                          normalize_code, normalize_text)
from deep_mermaid.data.splits import stratified_split  # noqa: E402
from deep_mermaid.eval.mermaid_validity import validate_mermaid  # noqa: E402

CAP = 5000             # max rows per type, ours + added
NEAR_DUP_CODE = 0.8    # Jaccard on code 3-gram shingles
MAX_TGT_LEN = 512      # configs/baseline.yaml data.max_tgt_len (incl. EOS)
MAX_SRC_LEN = 128      # data.max_src_len (incl. instruct prefix)
SEED = 0


def read_jsonl(p: Path) -> list[dict]:
    return [json.loads(line) for line in open(p, encoding="utf-8") if line.strip()] if p.exists() else []


def write_jsonl(p: Path, rows: list[dict]) -> None:
    with open(p, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def key(r: dict) -> str:
    return f"{r['source']}:{r['source_id']}"


def tokenizer():
    from transformers import AutoTokenizer
    return AutoTokenizer.from_pretrained("Qwen/Qwen3-Embedding-0.6B")


# ---------------------------------------------------------------- ours + frozen split

def load_ours() -> tuple[list[dict], list[dict]]:
    """Our rows with a frozen `split` column = today's stratified split. Returns (kept, dropped)."""
    from datasets import load_dataset

    rows = load_dataset(OURS[0], split="train", revision=OURS[1]).to_list()
    spec = DatasetSpec(name=OURS[0], text_field="prompt", code_field="output", type_field="diagram_type")
    exs = dedupe(filter_by_type(build_examples(rows, spec), list(ALL_TYPES), []))
    parts = stratified_split(exs, (0.8, 0.1, 0.1), SEED)
    split_of = {ex["id"]: s for s, v in parts.items() for ex in v}

    kept, dropped = [], []
    for r in rows:
        if r["diagram_type"] not in ALL_TYPES:
            dropped.append({"source": "ours", "source_id": str(r["source_row"]), "prompt": r["prompt"],
                            "output": r["output"], "reason": f"off_type:{r['diagram_type']}"})
            continue
        eid = example_id(OURS[0], normalize_text(r["prompt"]), normalize_code(r["output"]))
        kept.append({**r, "split": split_of[eid], "source": "Celiadraw/text-to-mermaid",
                     "source_id": str(r["source_row"])})
    n_test = sum(r["split"] == "test" for r in kept)
    n_test_ids = len({example_id(OURS[0], normalize_text(r["prompt"]), normalize_code(r["output"]))
                      for r in kept if r["split"] == "test"})
    if n_test_ids != len(parts["test"]):
        sys.exit(f"frozen split check FAILED: {n_test_ids} test ids vs {len(parts['test'])} from stratified_split")
    print(f"ours: {len(kept)} rows kept, {len(dropped)} off-type dropped; frozen split "
          f"{dict(Counter(r['split'] for r in kept))} ({n_test} test rows, {n_test_ids} unique ids)")
    return kept, dropped


# ---------------------------------------------------------------- collect

def collect(work: Path) -> None:
    from rules import apply_rules

    ours, dropped = load_ours()
    write_jsonl(work / "ours.jsonl", ours)
    tok = tokenizer()
    fixes = {r["key"]: r["output"] for r in read_jsonl(HERE / "llm_fixes.jsonl") if r.get("output")}

    dutch_ids = set((HERE / "lucas_dutch_ids.txt").read_text().split())
    cands: list[dict] = []
    for name in PRIORITY:
        rows = LOADERS[name]()
        n0 = len(rows)
        for r in rows:
            r["prompt"] = normalize_text(r["prompt"] or "")
            r["original_output"] = r["output"] or ""
            r["output"] = normalize_code(r["output"] or "")
            r["diagram_type"] = infer_diagram_type(r["output"])
            reason = None
            if not r["prompt"] or not r["output"]:
                reason = "empty"
            elif r["diagram_type"] not in ADDED_TYPES:
                reason = f"type_not_added:{r['diagram_type']}"
            elif name == "lucas" and r["source_id"] in dutch_ids:
                reason = "dutch"
            if reason:
                dropped.append({**r, "reason": reason})
            else:
                cands.append(r)
        print(f"{name}: {n0} rows, {sum(c['source'] == name for c in cands)} in our 6 added types after filters")

    # Validate; rules for failures; recorded LLM fixes for what rules can't fix.
    res = validate_mermaid([c["output"] for c in cands])
    bad = [i for i, v in enumerate(res) if not v.valid]
    ruled = [apply_rules(cands[i]["output"]) for i in bad]
    for i, code, v in zip(bad, ruled, validate_mermaid(ruled)):
        if v.valid:
            cands[i]["output"], res[i] = code, v
            cands[i]["fix_method"] = "rules"
    still = [i for i, v in enumerate(res) if not v.valid and key(cands[i]) in fixes]
    for i, v in zip(still, validate_mermaid([fixes[key(cands[i])] for i in still])):
        if v.valid:
            cands[i]["output"], res[i] = fixes[key(cands[i])], v
            cands[i]["fix_method"] = "llm"

    ours_keys = {code_key(normalize_code(r["output"])) for r in ours}
    vt_index = defaultdict(ShingleIndex)
    for r in ours:
        if r["split"] in ("val", "test"):
            vt_index[r["diagram_type"]].add(f"ours:{r['source_id']}", shingles(r["output"]))
    added_index = defaultdict(ShingleIndex)
    seen_keys: set[str] = set()
    mismatches, ok, needs_fix = [], [], []

    for c, v in zip(cands, res):
        c.setdefault("fix_method", "orig")
        t = c["diagram_type"]
        if not v.valid:
            c["error"] = v.error
            needs_fix.append(c)
            dropped.append({**c, "reason": "invalid"})
            continue
        if mermaid_type(v.detected_type) != t:
            dropped.append({**c, "reason": f"type_disagree:{v.detected_type}"})
            continue
        if prompt_type_mismatch(c["prompt"], t):
            mismatches.append(c)
            dropped.append({**c, "reason": "prompt_type_mismatch"})
            continue
        if len(tok(c["output"], add_special_tokens=False)["input_ids"]) + 1 > MAX_TGT_LEN:
            dropped.append({**c, "reason": "overlong_code"})
            continue
        k = code_key(c["output"])
        if k in ours_keys:
            dropped.append({**c, "reason": "dup_of_ours"})
            continue
        if k in seen_keys:
            dropped.append({**c, "reason": "dup_within_added"})
            continue
        sh = shingles(c["output"])
        near, j = vt_index[t].best(sh)
        if j >= NEAR_DUP_CODE:
            dropped.append({**c, "reason": "near_dup_val_test", "near": near, "jaccard": round(j, 3)})
            continue
        near, j = added_index[t].best(sh)
        if j >= NEAR_DUP_CODE:
            dropped.append({**c, "reason": "near_dup_added", "near": near, "jaccard": round(j, 3)})
            continue
        seen_keys.add(k)
        added_index[t].add(key(c), sh)
        ok.append(c)

    write_jsonl(work / "candidates.jsonl", ok)
    write_jsonl(work / "needs_fix.jsonl", needs_fix)
    write_jsonl(work / "mismatches.jsonl", mismatches)
    write_jsonl(work / "dropped_collect.jsonl", dropped)
    print_table("clean candidates (before cap)", ours, ok)
    print("dropped:", dict(Counter(d["reason"].split(":")[0] for d in dropped).most_common()))
    print(f"needs an LLM syntax fix: {len(needs_fix)}; prompt/code type mismatches for review: {len(mismatches)}")


def detect_dutch(work: Path, threshold: float = 0.35, review_from: float = 0.12) -> None:
    """Propose the Dutch Lucas rows: function-word rule OR dictionary OOV >= threshold.

    Writes work/lucas_dutch_proposed.txt and, for rows between review_from and threshold,
    work/dutch_review.tsv to check by hand. The committed lucas_dutch_ids.txt = the proposal
    + the Dutch rows found in that hand check; only it is read by `collect`, so the build
    doesn't depend on the local word list (/usr/share/dict/words, macOS web2 here).
    """
    from sources import load_lucas

    english = {w.strip().lower() for w in open("/usr/share/dict/words", encoding="utf-8")}
    flagged, review = [], []
    for r in load_lucas():
        code = normalize_code(r["output"] or "")
        oov = oov_ratio(r["prompt"], code, english)
        if is_dutch(r["prompt"], code) or oov >= threshold:
            flagged.append(r["source_id"])
        elif oov >= review_from:
            review.append((oov, r["source_id"], r["prompt"], " ".join(sorted(checks_vocab(code)))[:120]))
    (work / "lucas_dutch_proposed.txt").write_text("\n".join(flagged) + "\n")
    with open(work / "dutch_review.tsv", "w", encoding="utf-8") as f:
        for oov, sid, p, v in sorted(review, reverse=True):
            f.write(f"{sid}\t{oov:.2f}\t{p}\t{v}\n")
    print(f"flagged {len(flagged)} Lucas rows as Dutch; {len(review)} borderline rows in {work}/dutch_review.tsv")


def print_table(title: str, ours: list[dict], added: list[dict]) -> None:
    by = Counter((r["diagram_type"], r["source"]) for r in added)
    print(f"\n{title}")
    print(f"{'type':16s} {'ours':>6s} " + " ".join(f"{s[:12]:>12s}" for s in PRIORITY) + f" {'total':>7s}")
    for t in ALL_TYPES:
        o = sum(r["diagram_type"] == t for r in ours)
        cells = [by[(t, s)] for s in PRIORITY]
        print(f"{t:16s} {o:6d} " + " ".join(f"{c:12d}" for c in cells) + f" {o + sum(cells):7d}")
    print()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stage", choices=["detect-dutch", "collect", "fix-export", "fix-import",
                                       "rewrite-export", "rewrite-import", "finalize"])
    ap.add_argument("--work", default="data/mermaid-full/work")
    ap.add_argument("--out", default="data/mermaid-full")
    ap.add_argument("--verify", action="store_true",
                    help="finalize only: use the published LLM outputs and fail unless identical to it")
    ap.add_argument("--published-revision", help="HF commit of the published dataset, for --verify")
    args = ap.parse_args()
    work = Path(args.work)
    work.mkdir(parents=True, exist_ok=True)
    if args.stage == "detect-dutch":
        detect_dutch(work)
    elif args.stage == "collect":
        collect(work)
    else:
        import stages
        getattr(stages, args.stage.replace("-", "_"))(work, Path(args.out), args)


if __name__ == "__main__":
    main()
