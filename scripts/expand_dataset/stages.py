"""LLM stages (fix, rewrite) and finalize for build.py. See build.py's docstring for the order."""

from __future__ import annotations

import json
import math
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path
from statistics import median

from build import (CAP, MAX_SRC_LEN, OURS, PRIORITY, SEED, key, print_table, read_jsonl,  # noqa: F401
                   tokenizer, write_jsonl)
from checks import ADDED_TYPES, ALL_TYPES, needs_rewrite, rewrite_problems, template_ngrams, word_count
from llm import MODEL, custom_id, params, run_batch

from deep_mermaid.eval.mermaid_validity import validate_mermaid

REWRITE_PROMPT_VERSION = "v1"
NEAR_DUP_PROMPT = 0.92   # cosine of Qwen3-Embedding prompt vectors vs val/test prompts
RESERVE = 0.15           # extra rows rewritten for capped types, to refill rewrite/leakage drops
INSTRUCT_PREFIX = "Instruct: Describe a Mermaid diagram to generate\nQuery:"

TYPE_NAMES = {"sequenceDiagram": "sequence diagram", "classDiagram": "class diagram",
              "stateDiagram": "state diagram", "erDiagram": "ER diagram", "gantt": "Gantt chart",
              "mindmap": "mind map", "flowchart": "flowchart"}

# ---------------------------------------------------------------- fix

FIX_SYSTEM = """You fix Mermaid diagrams that fail to parse with Mermaid 12.3.

Rules:
- Make the smallest change that makes the diagram valid.
- Keep the diagram type, every entity, every label and the structure.
- Fix syntax only. Typical fixes: add missing ER cardinalities (default ||--o{), alias sequence
  participants whose names contain spaces, quote labels with special characters, remove trailing ';'.
- Reply with the fixed Mermaid code only: no explanation, no markdown fence."""


def _strip_fence(text: str) -> str:
    from deep_mermaid.data.preprocess import normalize_code
    return normalize_code(text or "")


def fix(work: Path, out: Path, args) -> None:
    rows = read_jsonl(work / "needs_fix.jsonl")
    fixes_path = Path(__file__).resolve().parent / "llm_fixes.jsonl"
    done = {r["key"]: r for r in read_jsonl(fixes_path)}
    todo = [r for r in rows if key(r) not in done]
    print(f"{len(rows)} rows need a syntax fix; {len(todo)} not tried yet")
    current = {key(r): (r["output"], r["error"]) for r in todo}
    for attempt in (1, 2, 3):
        if not current:
            break
        reqs = {custom_id(k, attempt): params(FIX_SYSTEM, f"Parser error: {err}\n\nDiagram:\n{code}", 8000, "low")
                for k, (code, err) in current.items()}
        res = run_batch(reqs, work / "llm_fix_responses.jsonl")
        texts = {k: _strip_fence(res[custom_id(k, attempt)]["text"]) for k in current}
        val = dict(zip(texts, validate_mermaid(list(texts.values()))))
        nxt = {}
        for k, v in val.items():
            if v.valid:
                done[k] = {"key": k, "output": texts[k], "attempts": attempt, "model": MODEL}
            else:
                nxt[k] = (texts[k] or current[k][0], v.error)
        current = nxt
    for k in current:
        done[k] = {"key": k, "output": None, "attempts": 3, "model": MODEL}
    write_jsonl(fixes_path, list(done.values()))
    print(f"fixed {sum(bool(r['output']) for r in done.values())}/{len(done)}; re-run `collect` to use them")


# ---------------------------------------------------------------- selection

def pool_order(cands: list[dict]) -> list[dict]:
    """Fill order: source priority, then a seeded shuffle within each source."""
    by = defaultdict(list)
    for c in cands:
        by[c["source"]].append(c)
    out = []
    for s in PRIORITY:
        rows = sorted(by[s], key=key)
        random.Random(f"{SEED}:{s}").shuffle(rows)
        out += rows
    return out


def rewrite_targets(ours: list[dict], cands: list[dict]) -> list[dict]:
    """Rows to rewrite: those needing it among each type's first need*(1+RESERVE) rows in fill order."""
    have = Counter(r["diagram_type"] for r in ours)
    taken = Counter()
    out = []
    for c in pool_order(cands):
        t = c["diagram_type"]
        if taken[t] >= math.ceil((CAP - have[t]) * (1 + RESERVE)):
            continue
        taken[t] += 1
        if needs_rewrite(c["prompt"], c["source"]):
            out.append(c)
    return out


# ---------------------------------------------------------------- rewrite

def few_shot(ours: list[dict]) -> str:
    rng = random.Random(f"{SEED}:fewshot")
    parts = []
    for t in ALL_TYPES:
        rows = sorted((r for r in ours if r["split"] == "train" and r["diagram_type"] == t
                       and 18 <= word_count(r["prompt"]) <= 35), key=lambda r: r["source_id"])
        for r in rng.sample(rows, 2):
            parts.append(f"<example>\n<code>\n{r['output']}\n</code>\n<description>{r['prompt']}</description>\n</example>")
    return "\n".join(parts)


def rewrite_system(ours: list[dict]) -> str:
    return f"""You write the natural-language request for a Mermaid diagram dataset. Given the Mermaid code
(and an original description, which may be too short, too long, templated, or even unrelated), write
the one description a person would have typed to get exactly this diagram.

Style (match the examples):
- 18 to 35 words, one or two plain sentences, usually starting with "Create", "Design", "Draw" or similar.
- Name the diagram type explicitly (e.g. "sequence diagram", "class diagram", "state diagram",
  "ER diagram", "Gantt chart", "mind map").
- Name the main entities and the key relations or steps, using the names from the code.
- Never mention anything that is not in the code. Do not list every label.
- No Mermaid syntax, no code, no markdown, no quotes around the answer.

The code is the ground truth: if the original description disagrees with it, ignore the description.
Reply with the description only.

Examples of the style, taken from the dataset:
{few_shot(ours)}"""


def rewrite(work: Path, out: Path, args) -> None:
    ours = read_jsonl(work / "ours.jsonl")
    cands = read_jsonl(work / "candidates.jsonl")
    targets = rewrite_targets(ours, cands)
    templates = template_ngrams([c["prompt"] for c in cands if c["source"] == "jeronimo"])
    (work / "template_ngrams.txt").write_text("\n".join(sorted(templates)) + "\n")
    system = rewrite_system(ours)
    (work / f"rewrite_system_{REWRITE_PROMPT_VERSION}.txt").write_text(system)

    done = {r["key"]: r for r in read_jsonl(work / "rewrites.jsonl")}
    todo = {key(c): c for c in targets if key(c) not in done}
    print(f"{len(targets)} rows to rewrite ({dict(Counter(c['source'] for c in targets))}); {len(todo)} not done yet")
    feedback: dict[str, list[str]] = {}
    for attempt in (1, 2):
        if not todo:
            break
        reqs = {}
        for k, c in todo.items():
            user = (f"Diagram type: {TYPE_NAMES[c['diagram_type']]}\n\n<code>\n{c['output']}\n</code>\n\n"
                    f"<original_description>{c['prompt']}</original_description>")
            if k in feedback:
                user += ("\n\nA previous answer was rejected because it " + "; ".join(feedback[k]) +
                         ". Write a new description that fixes this.")
            reqs[custom_id(k, attempt)] = params(system, user, 4000, "medium")
        res = run_batch(reqs, work / "rewrite_responses.jsonl")
        nxt = {}
        for k, c in todo.items():
            r = res[custom_id(k, attempt)]
            text = " ".join((r["text"] or "").split()).strip('"')
            probs = [r["error"]] if r["error"] else rewrite_problems(text, c["output"], c["diagram_type"], templates)
            if not probs:
                done[k] = {"key": k, "prompt": text, "attempts": attempt}
            elif attempt == 1:
                feedback[k], nxt[k] = probs, c
            else:
                done[k] = {"key": k, "prompt": None, "attempts": attempt, "problems": probs}
        todo = nxt
    write_jsonl(work / "rewrites.jsonl", list(done.values()))
    ok = sum(bool(r["prompt"]) for r in done.values())
    print(f"rewrites: {ok} passed, {len(done) - ok} failed both attempts")


# ---------------------------------------------------------------- finalize

def embed(texts: list[str], batch: int = 64):
    """Qwen3-Embedding last-token vectors, L2-normalized. CPU float32 so --verify is reproducible."""
    import torch
    from transformers import AutoModel, AutoTokenizer

    tok = AutoTokenizer.from_pretrained("Qwen/Qwen3-Embedding-0.6B", padding_side="left")
    model = AutoModel.from_pretrained("Qwen/Qwen3-Embedding-0.6B", torch_dtype=torch.float32).eval()
    out = []
    with torch.no_grad():
        for i in range(0, len(texts), batch):
            enc = tok(texts[i:i + batch], padding=True, truncation=True, max_length=192, return_tensors="pt")
            h = model(**enc).last_hidden_state[:, -1]
            out.append(torch.nn.functional.normalize(h, dim=-1))
    return torch.cat(out)


COLUMNS = ["prompt", "output", "diagram_type", "split", "source", "source_id", "fix_method",
           "original_output", "source_row", "prompt_original", "prompt_rewritten", "rewrite_model",
           "rewrite_prompt_version"]


def finalize(work: Path, out: Path, args) -> None:
    ours = read_jsonl(work / "ours.jsonl")
    cands = read_jsonl(work / "candidates.jsonl")
    if args.verify:
        rewrites, published = _published_rewrites(args.published_revision)
    else:
        rewrites = {r["key"]: r["prompt"] for r in read_jsonl(work / "rewrites.jsonl") if r["prompt"]}
    tok = tokenizer()
    dropped = []

    pool = []
    for c in pool_order(cands):
        k = key(c)
        row = {**c, "prompt_original": c["prompt"], "prompt_rewritten": False,
               "rewrite_model": None, "rewrite_prompt_version": None}
        if needs_rewrite(c["prompt"], c["source"]):
            if k not in rewrites:
                continue  # not rewritten (beyond reserve) or rewrite failed: not available
            row.update(prompt=rewrites[k], prompt_rewritten=True, rewrite_model=MODEL,
                       rewrite_prompt_version=REWRITE_PROMPT_VERSION)
        if len(tok(INSTRUCT_PREFIX + row["prompt"])["input_ids"]) > MAX_SRC_LEN:
            dropped.append({**row, "reason": "overlong_prompt"})
            continue
        pool.append(row)

    # Leakage: drop added rows whose final prompt is too close to any val/test prompt.
    vt = [r for r in ours if r["split"] in ("val", "test")]
    print(f"embedding {len(pool)} candidate prompts and {len(vt)} val/test prompts (CPU) ...")
    sim = embed([r["prompt"] for r in pool]) @ embed([r["prompt"] for r in vt]).T
    best, arg = sim.max(dim=1)
    near = []
    kept_pool = []
    for row, b, a in zip(pool, best.tolist(), arg.tolist()):
        if b >= NEAR_DUP_PROMPT:
            dropped.append({**row, "reason": "near_dup_prompt_val_test", "near": vt[a]["prompt"], "cosine": round(b, 4)})
        else:
            kept_pool.append(row)
        near.append((b, row["prompt"], vt[a]["prompt"]))

    # Cap and fill.
    have = Counter(r["diagram_type"] for r in ours)
    added = []
    for row in kept_pool:
        t = row["diagram_type"]
        if have[t] >= CAP:
            continue
        have[t] += 1
        added.append({**row, "split": "train", "source_row": None})

    final = [{**r, "prompt_original": None, "prompt_rewritten": False, "rewrite_model": None,
              "rewrite_prompt_version": None} for r in ours] + added
    final = [{c: r.get(c) for c in COLUMNS} for r in final]
    bad = [r["source_id"] for r, v in zip(final, validate_mermaid([r["output"] for r in final])) if not v.valid]
    if bad:
        sys.exit(f"{len(bad)} final rows do not parse, e.g. {bad[:5]}")

    out.mkdir(parents=True, exist_ok=True)
    _write(out, final, dropped + read_jsonl(work / "dropped_collect.jsonl"), work, near)
    print_table("final dataset", ours, added)

    if args.verify:
        ref = sorted(published, key=lambda r: (r["source"], r["source_id"]))
        mine = sorted(final, key=lambda r: (r["source"], r["source_id"]))
        if ref != mine:
            n = sum(a != b for a, b in zip(ref, mine)) + abs(len(ref) - len(mine))
            sys.exit(f"verify FAILED: {n} rows differ from {OURS[0]}@{args.published_revision[:7]}")
        print(f"verify OK: identical to {OURS[0]}@{args.published_revision[:7]}")


def _published_rewrites(rev: str):
    from datasets import load_dataset
    if not rev:
        sys.exit("--verify needs --published-revision <HF commit of the published dataset>")
    pub = load_dataset(OURS[0], split="train", revision=rev).to_list()
    pub = [{c: r.get(c) for c in COLUMNS} for r in pub]
    return {f"{r['source']}:{r['source_id']}": r["prompt"] for r in pub if r["prompt_rewritten"]}, pub


def _write(out: Path, final: list[dict], dropped: list[dict], work: Path, near: list) -> None:
    from datasets import Dataset

    Dataset.from_list(final).to_parquet(out / "train.parquet")
    import csv
    with open(out / "train.csv", "w", newline="", encoding="utf-8-sig") as f:  # BOM: opens cleanly in Excel
        w = csv.DictWriter(f, fieldnames=COLUMNS)
        w.writeheader()
        w.writerows(final)
    keep = ["source", "source_id", "diagram_type", "reason", "prompt", "output", "near", "jaccard", "cosine"]
    write_jsonl(out / "dropped.jsonl", [{k: d.get(k) for k in keep if d.get(k) is not None} for d in dropped])
    write_jsonl(out / "prompt_type_mismatches.jsonl",
                [{k: d.get(k) for k in ("source", "source_id", "diagram_type", "prompt", "output")}
                 for d in read_jsonl(work / "mismatches.jsonl")])
    _summary(out, final, dropped, near)


def _summary(out: Path, final: list[dict], dropped: list[dict], near: list) -> None:
    srcs = ["Celiadraw/text-to-mermaid"] + PRIORITY
    lines = ["# Build summary", "", "## Rows per type and source", "",
             "| type | " + " | ".join(srcs) + " | total |", "|---" * (len(srcs) + 2) + "|"]
    c = Counter((r["diagram_type"], r["source"]) for r in final)
    for t in ALL_TYPES:
        cells = [c[(t, s)] for s in srcs]
        lines.append(f"| {t} | " + " | ".join(map(str, cells)) + f" | {sum(cells)} |")
    lines += ["", "## Prompt length (words) by source, final prompts", "", "| source | rows | rewritten | p5 | p50 | p95 |",
              "|---|---|---|---|---|---|"]
    for s in srcs:
        w = sorted(word_count(r["prompt"]) for r in final if r["source"] == s)
        if w:
            nr = sum(r["prompt_rewritten"] for r in final if r["source"] == s)
            lines.append(f"| {s} | {len(w)} | {nr} | {w[len(w) // 20]} | {median(w):.0f} | {w[len(w) * 19 // 20]} |")
    lines += ["", "## Dropped rows by reason", "", "| reason | rows |", "|---|---|"]
    for r, n in Counter(d["reason"].split(":")[0] for d in dropped).most_common():
        lines.append(f"| {r} | {n} |")
    lines += ["", f"## Closest prompts to val/test (cosine; dropped at >= {NEAR_DUP_PROMPT})", ""]
    for b, p, q in sorted(near, reverse=True)[:15]:
        lines.append(f"- {b:.3f}: \"{p}\"  ↔  \"{q}\"")
    (out / "summary.md").write_text("\n".join(lines) + "\n")
    print(f"wrote {out}/train.parquet, train.csv, dropped.jsonl, prompt_type_mismatches.jsonl, summary.md")
