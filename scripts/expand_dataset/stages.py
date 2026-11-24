"""LLM stages (fix, rewrite) and finalize for build.py. See build.py's docstring for the order."""

from __future__ import annotations

import hashlib
import json
import math
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path
from statistics import median

from build import (CAP, MAX_SRC_LEN, OURS, PRIORITY, SEED, key, print_table, read_jsonl,  # noqa: F401
                   tokenizer, write_jsonl)
from checks import ADDED_TYPES, ALL_TYPES, needs_rewrite, prompt_named_types, rewrite_problems, template_ngrams, word_count

from deep_mermaid.eval.mermaid_validity import validate_mermaid

REWRITE_PROMPT_VERSION = "v1"
NEAR_DUP_PROMPT = 0.92   # cosine of Qwen3-Embedding prompt vectors vs val/test prompts
RESERVE = 0.10           # extra rows rewritten, to refill rewrite/leakage drops
SOURCE_LIMIT = {"jeronimo": 1000}  # max added rows per type from a source (templated; costly to rewrite)
INSTRUCT_PREFIX = "Instruct: Describe a Mermaid diagram to generate\nQuery:"

TYPE_NAMES = {"sequenceDiagram": "sequence diagram", "classDiagram": "class diagram",
              "stateDiagram": "state diagram", "erDiagram": "ER diagram", "gantt": "Gantt chart",
              "mindmap": "mind map", "flowchart": "flowchart"}

# ---------------------------------------------------------------- fix
# LLM steps run as Claude Code subagents on Claude Haiku (no API key needed): `*-export` writes
# task files, a Haiku agent per file writes the answers next to it, `*-import` checks them.

MODEL = "claude-haiku-5-5 (Claude Code subagent)"
FIXES_PATH = Path(__file__).resolve().parent / "llm_fixes.jsonl"

FIX_RULES = """Fix Mermaid diagrams that fail to parse with Mermaid 12.3.
- Make the smallest change that makes the diagram valid.
- Keep the diagram type, every entity, every label and the structure.
- Fix syntax only. Typical fixes: add missing ER cardinalities (default ||--o{), quote multi-word
  relationship labels, remove stray `end` lines, alias sequence participants whose names contain spaces.
- Write only the fixed Mermaid code to the output file: no explanation, no markdown fence."""


def _rounds(d: Path) -> list[Path]:
    return sorted(p for p in d.glob("round_*") if p.is_dir())


def fix_export(work: Path, out: Path, args) -> None:
    d = work / "fix"
    done = {r["key"]: r for r in read_jsonl(FIXES_PATH)}
    prev = _rounds(d)
    if prev:
        state = json.loads((prev[-1] / "state.json").read_text())
        todo = {k: v for k, v in state["retry"].items() if k not in done}
    else:
        todo = {key(r): {"code": r["output"], "error": r["error"]} for r in read_jsonl(work / "needs_fix.jsonl")
                if key(r) not in done}
    if not todo:
        print("nothing to fix")
        return
    rd = (d / f"round_{len(prev) + 1}").resolve()
    (rd / "out").mkdir(parents=True, exist_ok=True)
    ids = {}
    lines = [FIX_RULES, "", f"For each item N below, write the fixed code to {rd / 'out'}/N.mmd", ""]
    for i, (k, v) in enumerate(sorted(todo.items())):
        ids[f"{i:03d}"] = k
        lines += [f"## Item {i:03d}", f"Parser error: {v['error']}", "```", v["code"], "```", ""]
    (rd / "task.md").write_text("\n".join(lines))
    (rd / "state.json").write_text(json.dumps({"ids": ids, "todo": todo, "retry": {}}, indent=1))
    print(f"wrote {rd / 'task.md'} ({len(todo)} diagrams)")


def fix_import(work: Path, out: Path, args) -> None:
    from deep_mermaid.data.preprocess import normalize_code

    rd = _rounds(work / "fix")[-1]
    state = json.loads((rd / "state.json").read_text())
    done = {r["key"]: r for r in read_jsonl(FIXES_PATH)}
    answers = {}
    for i, k in state["ids"].items():
        f = rd / "out" / f"{i}.mmd"
        answers[k] = normalize_code(f.read_text()) if f.exists() else ""
    retry = {}
    attempt = len(_rounds(work / "fix"))
    for (k, code), v in zip(answers.items(), validate_mermaid(list(answers.values()))):
        if v.valid:
            done[k] = {"key": k, "output": code, "attempts": attempt, "model": MODEL}
        elif attempt < 3:
            retry[k] = {"code": code or state["todo"][k]["code"], "error": v.error}
        else:
            done[k] = {"key": k, "output": None, "attempts": attempt, "model": MODEL}
    state["retry"] = retry
    (rd / "state.json").write_text(json.dumps(state, indent=1))
    write_jsonl(FIXES_PATH, list(done.values()))
    print(f"round {attempt}: {sum(v['attempts'] == attempt and bool(v['output']) for v in done.values())} fixed, "
          f"{len(retry)} to retry (run fix-export again)" + ("" if retry else "; now re-run `collect`"))


# ---------------------------------------------------------------- selection

def pool_order(cands: list[dict]) -> list[dict]:
    """Fill order: source priority, then a seeded hash of the row key. A per-row hash (not a
    shuffle) keeps everyone else's position when a row is added or removed upstream."""
    rank = {s: i for i, s in enumerate(PRIORITY)}
    return sorted(cands, key=lambda c: (rank[c["source"]],
                                        hashlib.sha1(f"{SEED}:{key(c)}".encode()).hexdigest()))


def _fill(ours: list[dict], rows: list[dict], slack: float = 0.0) -> list[dict]:
    """Take rows in order, up to CAP per type (ours included) and SOURCE_LIMIT per (type, source)."""
    have = Counter(r["diagram_type"] for r in ours)
    room = {t: math.ceil((CAP - have[t]) * (1 + slack)) for t in ALL_TYPES}
    per_src = Counter()
    out = []
    for c in rows:
        t, s = c["diagram_type"], c["source"]
        lim = SOURCE_LIMIT.get(s)
        if room[t] <= 0 or (lim is not None and per_src[(t, s)] >= math.ceil(lim * (1 + slack))):
            continue
        room[t] -= 1
        per_src[(t, s)] += 1
        out.append(c)
    return out


def rewrite_targets(ours: list[dict], cands: list[dict], accepted: set[str] = frozenset()) -> list[dict]:
    """Rows to rewrite: those needing it among the rows _fill would use, plus RESERVE.
    Rows that already have an accepted rewrite go first, so earlier work is reused."""
    order = sorted(pool_order(cands), key=lambda c: key(c) not in accepted)  # stable: keeps pool order
    order = sorted(order, key=lambda c: PRIORITY.index(c["source"]))
    return [c for c in _fill(ours, order, RESERVE) if needs_rewrite(c["prompt"], c["source"])]


# ---------------------------------------------------------------- rewrite

def few_shot(ours: list[dict]) -> str:
    rng = random.Random(f"{SEED}:fewshot")
    parts = []
    for t in ALL_TYPES:
        rows = sorted((r for r in ours if r["split"] == "train" and r["diagram_type"] == t
                       and 18 <= word_count(r["prompt"]) <= 35
                       and t in prompt_named_types(r["prompt"])), key=lambda r: r["source_id"])
        for r in rng.sample(rows, 2):
            parts.append(f"<example>\n<code>\n{r['output']}\n</code>\n<description>{r['prompt']}</description>\n</example>")
    return "\n".join(parts)


def rewrite_system(ours: list[dict]) -> str:
    return f"""# Rewrite instructions ({REWRITE_PROMPT_VERSION})

You write the natural-language request for a Mermaid diagram dataset. Given the Mermaid code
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

Output: for every item `## rNNNNN` in your chunk file, write one line `rNNNNN<TAB>description` to the
output file named in your task (UTF-8, one line per item, a real tab character, no header, nothing else).

Examples of the style, taken from the dataset:
{few_shot(ours)}"""


CHUNK = 200


def rewrite_export(work: Path, out: Path, args) -> None:
    """Write chunk files for Haiku agents: round 1 = all targets, later rounds = rejected answers + reasons."""
    ours = read_jsonl(work / "ours.jsonl")
    cands = read_jsonl(work / "candidates.jsonl")
    by_key = {key(c): c for c in cands}
    templates = template_ngrams([c["prompt"] for c in cands if c["source"] == "jeronimo"],
                                allowed=[r["prompt"] for r in ours])
    (work / "template_ngrams.txt").write_text("\n".join(sorted(templates)) + "\n")
    d = work / "rewrite"
    done = {r["key"]: r for r in read_jsonl(work / "rewrites.jsonl")}
    prev = _rounds(d)
    accepted = {k for k, r in done.items() if r["prompt"]}
    needed = {key(c) for c in rewrite_targets(ours, cands, accepted)}
    retry = {}
    for rd0 in prev:
        st = json.loads((rd0 / "state.json").read_text())
        retry.update(st["retry"])
        retry = {k: v for k, v in retry.items() if k not in done}
    # needed rows: with feedback if a previous answer was rejected, else fresh
    todo = {k: retry.get(k) for k in sorted(needed) if k not in done}
    if not todo:
        print("nothing to rewrite")
        return
    rd = (d / f"round_{len(prev) + 1}").resolve()
    rd.mkdir(parents=True, exist_ok=True)
    (d / f"instructions_{REWRITE_PROMPT_VERSION}.md").write_text(rewrite_system(ours))
    keys = sorted(todo)
    chunks = {}
    for ci in range(0, len(keys), CHUNK):
        name = f"chunk_{ci // CHUNK:03d}"
        lines, ids = [], {}
        for j, k in enumerate(keys[ci:ci + CHUNK]):
            c = by_key[k]
            rid = f"r{ci + j:05d}"
            ids[rid] = k
            lines += [f"## {rid}", f"Diagram type: {TYPE_NAMES[c['diagram_type']]}",
                      f"Original description: {c['prompt']}"]
            if todo[k]:
                lines.append(f"Your previous answer was rejected because it {'; '.join(todo[k])}. "
                             "Write a new description that fixes this.")
            lines += ["```", c["output"], "```", ""]
        (rd / f"{name}.md").write_text("\n".join(lines))
        chunks[name] = ids
    (rd / "state.json").write_text(json.dumps({"chunks": chunks, "feedback": todo, "retry": {}}, indent=1))
    print(f"wrote {len(chunks)} chunks ({len(keys)} rows) to {rd}")


def rewrite_import(work: Path, out: Path, args) -> None:
    """Check the answers of every finished chunk not imported yet (safe to run repeatedly)."""
    d = work / "rewrite"
    rounds = _rounds(d)
    rd, attempt = rounds[-1], len(rounds)
    state = json.loads((rd / "state.json").read_text())
    state.setdefault("imported", [])
    by_key = {key(c): c for c in read_jsonl(work / "candidates.jsonl")}
    templates = set((work / "template_ngrams.txt").read_text().split("\n")) - {""}
    done = {r["key"]: r for r in read_jsonl(work / "rewrites.jsonl")}
    waiting = []
    for name, ids in state["chunks"].items():
        if name in state["imported"]:
            continue
        files = sorted(rd.glob(f"{name}.out.tsv")) + sorted(rd.glob(f"{name}.part*.tsv"))
        if not files or not (rd / f"{name}.done").exists() and not (rd / f"{name}.out.tsv").exists():
            waiting.append(name)
            continue
        answers = {}
        for line in (ln for f in files for ln in f.read_text(encoding="utf-8").splitlines()):
            if "\t" in line:
                rid, text = line.split("\t", 1)
                answers[rid.strip()] = " ".join(text.split()).strip('"')
        for rid, k in ids.items():
            c = by_key.get(k)
            if c is None:  # row no longer a candidate after a re-run of collect
                continue
            text = answers.get(rid, "")
            probs = rewrite_problems(text, c["output"], c["diagram_type"], templates) if text else ["gave no answer"]
            if not probs:
                done[k] = {"key": k, "prompt": text, "attempts": attempt}
            elif k not in state["feedback"] or not state["feedback"][k]:
                state["retry"][k] = probs  # first rejection: one more try with the reasons
            else:
                done[k] = {"key": k, "prompt": None, "attempts": attempt, "problems": probs}
        state["imported"].append(name)
    (rd / "state.json").write_text(json.dumps(state, indent=1))
    write_jsonl(work / "rewrites.jsonl", list(done.values()))
    ok = sum(bool(r["prompt"]) for r in done.values())
    print(f"round {attempt}: {len(state['imported'])}/{len(state['chunks'])} chunks imported; {ok} rewrites "
          f"accepted in total; {len(state['retry'])} to retry; {sum(r['prompt'] is None for r in done.values())} "
          f"failed for good" + (f"; waiting for {len(waiting)} chunks" if waiting else ""))
    if not waiting and state["retry"] and attempt < 2:
        print("all chunks in: run rewrite-export for the retry round")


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

    # Cap and fill (pool order; SOURCE_LIMIT per type and source).
    added = [{**row, "split": "train", "source_row": None} for row in _fill(ours, kept_pool)]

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
