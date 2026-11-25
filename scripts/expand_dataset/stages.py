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

from build import (CAP, MAX_SRC_LEN, NEAR_DUP_CODE, OURS, PRIORITY, SEED, key, print_table,  # noqa: F401
                   read_jsonl, tokenizer, write_jsonl)
from checks import (ADDED_TYPES, ALL_TYPES, ShingleIndex, needs_rewrite, prompt_named_types,  # noqa: F401
                    rewrite_problems, shingles, template_ngrams, word_count)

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

def embed(texts: list[str], batch: int = 64, cache: Path | None = None):
    """Qwen3-Embedding last-token vectors, L2-normalized. CPU float32 so --verify is reproducible.
    `cache` (a .pt file keyed by prompt hash) skips prompts embedded before; --verify passes None."""
    import torch

    def h(t: str) -> str:
        return hashlib.sha1(t.encode()).hexdigest()

    store = torch.load(cache) if cache and cache.exists() else {}
    todo = sorted({t for t in texts if h(t) not in store})
    if todo:
        from transformers import AutoModel, AutoTokenizer

        tok = AutoTokenizer.from_pretrained("Qwen/Qwen3-Embedding-0.6B", padding_side="left")
        model = AutoModel.from_pretrained("Qwen/Qwen3-Embedding-0.6B", dtype=torch.float32).eval()
        with torch.no_grad():
            for i in range(0, len(todo), batch):
                part = todo[i:i + batch]
                enc = tok(part, padding=True, truncation=True, max_length=192, return_tensors="pt")
                v = torch.nn.functional.normalize(model(**enc).last_hidden_state[:, -1], dim=-1)
                store.update({h(t): x for t, x in zip(part, v)})
        if cache:
            torch.save(store, cache)
    return torch.stack([store[h(t)] for t in texts])


COLUMNS = ["prompt", "output", "diagram_type", "split", "split_v2", "source", "source_id", "fix_method",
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

    # Cap and fill (pool order; SOURCE_LIMIT per type and source). Near-duplicates of other rows are
    # kept: the group-aware split below puts each near-duplicate group on one side, so none can leak.
    added = [{**row, "source_row": None, "split_v2": None} for row in _fill(ours, pool)]
    final = [{**r, "split_v2": r["split"], "prompt_original": None, "prompt_rewritten": False,
              "rewrite_model": None, "rewrite_prompt_version": None} for r in ours] + added
    final = [{c: r.get(c) for c in COLUMNS} for r in final]
    bad = [r["source_id"] for r, v in zip(final, validate_mermaid([r["output"] for r in final])) if not v.valid]
    if bad:
        sys.exit(f"{len(bad)} final rows do not parse, e.g. {bad[:5]}")

    print(f"embedding {len(final)} prompts (CPU) ...")
    vecs = embed([r["prompt"] for r in final], cache=None if args.verify else work / "embed_cache.pt")
    groups = near_dup_groups(final, vecs)
    gstats = assign_group_splits(final, groups)
    leak = leakage_report(final, vecs)

    out.mkdir(parents=True, exist_ok=True)
    _write(out, final, dropped + read_jsonl(work / "dropped_collect.jsonl"), work, gstats, leak)
    print_table("final dataset", ours, added)
    for line in _split_lines(final, gstats) + [""] + _leak_lines(leak):
        print(line)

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


# ---------------------------------------------------------------- group-aware split
# Two rows of the same type are near-duplicates if their prompts have cosine >= NEAR_DUP_PROMPT or their
# code has 3-gram Jaccard >= NEAR_DUP_CODE. Near-duplicates are linked into groups (connected
# components), and whole groups are assigned to train/val/test, so no val/test row has a near-duplicate
# in train. Groups too big to place without skewing a held-out split go to train.

SPLIT_RATIOS = (0.8, 0.1, 0.1)  # train/val/test, per type, by rows
MAX_HELDOUT_GROUP = 0.02        # a group over this share of its type's rows goes to train


def _pairs_prompt(vecs) -> list[tuple[int, int]]:
    import torch

    sim = vecs @ vecs.T
    i, j = torch.nonzero(torch.triu(sim >= NEAR_DUP_PROMPT, diagonal=1), as_tuple=True)
    return list(zip(i.tolist(), j.tolist()))


def _pairs_code(codes: list[str]) -> list[tuple[int, int]]:
    import numpy as np
    from scipy.sparse import csr_matrix, triu

    vocab: dict[str, int] = {}
    rows, cols = [], []
    for r, code in enumerate(codes):
        for s in shingles(code):
            rows.append(r)
            cols.append(vocab.setdefault(s, len(vocab)))
    m = csr_matrix((np.ones(len(rows), dtype=np.float32), (rows, cols)), shape=(len(codes), len(vocab)))
    m.data[:] = 1.0  # duplicate shingles count once
    size = np.asarray(m.sum(axis=1)).ravel()
    inter = triu(m @ m.T, k=1).tocoo()
    jac = inter.data / (size[inter.row] + size[inter.col] - inter.data)
    keep = jac >= NEAR_DUP_CODE
    return list(zip(inter.row[keep].tolist(), inter.col[keep].tolist()))


def near_dup_groups(final: list[dict], vecs) -> list[list[int]]:
    """Near-duplicate groups (lists of row indices into `final`), within each type."""
    parent = list(range(len(final)))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for t in ALL_TYPES:
        ix = [i for i, r in enumerate(final) if r["diagram_type"] == t]
        if not ix:
            continue
        pairs = _pairs_prompt(vecs[ix]) + _pairs_code([final[i]["output"] for i in ix])
        for a, b in pairs:
            ra, rb = find(ix[a]), find(ix[b])
            if ra != rb:
                parent[max(ra, rb)] = min(ra, rb)
    groups = defaultdict(list)
    for i in range(len(final)):
        groups[find(i)].append(i)
    return list(groups.values())


def _group_rank(final: list[dict], g: list[int]) -> str:
    """Seeded hash of the group's smallest row key: stable under unrelated changes."""
    return hashlib.sha1(f"{SEED}:group:{min(key(final[i]) for i in g)}".encode()).hexdigest()


def assign_group_splits(final: list[dict], groups: list[list[int]]) -> dict:
    """Set `split` on every row, whole groups at a time; returns per-type group stats."""
    stats = {}
    for t in ALL_TYPES:
        gs = [g for g in groups if final[g[0]]["diagram_type"] == t]
        n = sum(map(len, gs))
        if not n:
            continue
        target = {"test": round(n * SPLIT_RATIOS[2]), "val": round(n * SPLIT_RATIOS[1])}
        have = {"test": 0, "val": 0}
        big = 0
        for g in sorted(gs, key=lambda g: _group_rank(final, g)):
            s = "train"
            if len(g) <= MAX_HELDOUT_GROUP * n:
                # fill whichever of test/val is less full, so a short pool is shared evenly
                for cand in sorted(("test", "val"), key=lambda c: have[c] / max(target[c], 1)):
                    if have[cand] + len(g) <= target[cand]:
                        s = cand
                        have[cand] += len(g)
                        break
            else:
                big += len(g)
            for i in g:
                final[i]["split"] = s
        sizes = sorted(map(len, gs), reverse=True)
        stats[t] = {"rows": n, "groups": len(gs), "singletons": sum(x == 1 for x in sizes),
                    "largest": sizes[:3], "big_to_train": big}
    return stats


def leakage_report(final: list[dict], vecs) -> dict:
    """For every val/test row: closest same-type train prompt (cosine) and train code (Jaccard)."""
    rows = []
    for t in ALL_TYPES:
        tr = [i for i, r in enumerate(final) if r["diagram_type"] == t and r["split"] == "train"]
        ho = [i for i, r in enumerate(final) if r["diagram_type"] == t and r["split"] != "train"]
        if not tr or not ho:
            continue
        cos, arg = (vecs[ho] @ vecs[tr].T).max(dim=1)
        idx = ShingleIndex()
        for i in tr:
            idx.add(key(final[i]), shingles(final[i]["output"]))
        for i, c, a in zip(ho, cos.tolist(), arg.tolist()):
            r = final[i]
            _, j = idx.best(shingles(r["output"]))
            rows.append({"diagram_type": t, "split": r["split"],
                         "origin": "added" if r["source"] in PRIORITY else "ours",
                         "cosine": c, "jaccard": j, "prompt": r["prompt"], "near": final[tr[a]]["prompt"]})
    return {"rows": rows}


def _leak_lines(leak: dict) -> list[str]:
    rows = leak["rows"]
    lines = [f"A val/test row counts as leaked if its prompt has cosine >= {NEAR_DUP_PROMPT} to a same-type train "
             f"prompt, or its code has 3-gram Jaccard >= {NEAR_DUP_CODE} to a same-type train diagram.", "",
             "| type | origin | val/test rows | prompt leak | code leak | max cosine | max Jaccard |",
             "|---|---|---|---|---|---|---|"]
    for t in ALL_TYPES:
        for o in ("ours", "added"):
            g = [r for r in rows if r["diagram_type"] == t and r["origin"] == o]
            if g:
                p = sum(r["cosine"] >= NEAR_DUP_PROMPT for r in g)
                c = sum(r["jaccard"] >= NEAR_DUP_CODE for r in g)
                lines.append(f"| {t} | {o} | {len(g)} | {p} | {c} | {max(r['cosine'] for r in g):.3f} "
                             f"| {max(r['jaccard'] for r in g):.3f} |")
    return lines


def _split_lines(final: list[dict], gstats: dict) -> list[str]:
    sc = Counter((r["diagram_type"], r["split"]) for r in final)
    v2 = Counter((r["diagram_type"], r["split"]) for r in final if r["split_v2"] == "test")
    lines = [f"Whole near-duplicate groups go to one split; a group over {MAX_HELDOUT_GROUP:.0%} of its type's rows "
             "goes to train. `split_v2` keeps v2's assignment for our original rows.", "",
             "| type | train | val | test | groups | singletons | largest groups | rows in big groups | "
             "v2 test rows now in test |", "|---|---|---|---|---|---|---|---|---|"]
    for t in ALL_TYPES:
        s = gstats.get(t)
        if not s:
            continue
        n_v2 = sum(v2[(t, x)] for x in ("train", "val", "test"))
        lines.append(f"| {t} | {sc[(t, 'train')]} | {sc[(t, 'val')]} | {sc[(t, 'test')]} | {s['groups']} | "
                     f"{s['singletons']} | {', '.join(map(str, s['largest']))} | {s['big_to_train']} | "
                     f"{v2[(t, 'test')]} of {n_v2} |")
    return lines


# ---------------------------------------------------------------- outputs

def _write(out: Path, final: list[dict], dropped: list[dict], work: Path, gstats: dict, leak: dict) -> None:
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
    _summary(out, final, dropped, gstats, leak)


def _summary(out: Path, final: list[dict], dropped: list[dict], gstats: dict, leak: dict) -> None:
    srcs = ["Celiadraw/text-to-mermaid"] + PRIORITY
    lines = ["# Build summary", "", "## Rows per type and source", "",
             "| type | " + " | ".join(srcs) + " | total |", "|---" * (len(srcs) + 2) + "|"]
    c = Counter((r["diagram_type"], r["source"]) for r in final)
    for t in ALL_TYPES:
        cells = [c[(t, s)] for s in srcs]
        lines.append(f"| {t} | " + " | ".join(map(str, cells)) + f" | {sum(cells)} |")
    lines += ["", "## Split (group-aware)", ""] + _split_lines(final, gstats)
    lines += ["", "## Leakage check: val/test rows vs train", ""] + _leak_lines(leak)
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
    lines += ["", "## Closest val/test prompts to train (cosine)", ""]
    for r in sorted(leak["rows"], key=lambda r: -r["cosine"])[:15]:
        lines.append(f"- {r['cosine']:.3f} [{r['diagram_type']}]: \"{r['prompt']}\"  ↔  \"{r['near']}\"")
    (out / "summary.md").write_text("\n".join(lines) + "\n")
    print(f"wrote {out}/train.parquet, train.csv, dropped.jsonl, prompt_type_mismatches.jsonl, summary.md")
