# Structured PR 4: Dataset with gold graphs (v7) and description review

Branch: `structured/04-dataset-graphs` · Depends on: PR 3b (v6, merged) · Architecture: [00-architecture.md](00-architecture.md) §4, §4a, §6 · Previous: [003b-dataset-v6.md](003b-dataset-v6.md)

## Goal
Store every row's gold graph in the HF dataset, so Part 1, Part 2 and the graph metrics all load the same graphs and nobody re-runs the extractor. Then use the graphs to find rows whose **code doesn't match its description** (architecture §4a), and fix or drop them in train/val.

## Facts (measured on v6, 18,050 rows)
- **The graph tools are complete:** every row parses, renders to valid Mermaid, round-trips to the same graph, and has its IDs renamed. All four are 100.0% for all 7 types.
- **Graph JSON size:** p50 1,405 characters, p99 7,635, max 13,754. About 33M characters in total, roughly 9–10M tokens.
- **The frozen `split` column** means dropping or fixing a row moves no other row between splits.
- **Batch API prices:** Haiku 5.5 is $0.05 / $0.25 per 1M input/output tokens, Sonnet 5.5 is $1 / $5.

## Part A: graph columns (v7)
1. **`scripts/add_graphs/build.py`** loads v6, runs the extractor and `canonicalize_ids`, and adds two columns:
   - **`graph`:** the gold graph as a JSON string (`Graph.to_json()`), in **canonical entity order** (§4). `Entity.id` is kept for debugging.
   - **`output_renamed`:** the target code for Part 2 and for BLEU/chrF (§6): IDs renamed to `n0, n1, …`, with styling, notes and comments removed.
2. It writes the result **locally** (`data/mermaid-v7/`: parquet, plus a CSV for browsing).
3. **Checks:** every row has a graph; `Graph.from_json(graph)` gives back the same graph; `output_renamed` validates and extracts to the same graph; every other column is byte-identical to v6.
4. `--verify` rebuilds both columns and fails unless they match the published revision. `--upload` publishes tag **v7** and updates the card.
5. **Loader:** `Example` gains optional `graph` and `code_renamed` fields, read when `data.datasets[].graph_field` / `renamed_code_field` are set. The baseline config doesn't set them, so the baseline is unaffected.

## Part B: description ↔ code review on a sample (§4a)
**Decided (2026-11-27): review a subsample, not every row.** The goal is to measure how often a description and its code disagree, per type, and to remove the bad rows we find. Cleaning the whole dataset is not a goal.

1. **Sample:** 150 rows per type (1,050 in total), stratified by split in proportion to its size, with a fixed seed. Gantt has only 78 val/test rows, so every split keeps at least 10 rows per type.
2. **Claude review** (`scripts/review_graphs/`): for each sampled row, Claude sees the **description and the code** and **flags** mismatches with a reason and a severity. It never rewrites code, which would bias the data toward Claude's style.
   - **Why the code and not the graph JSON:** the graph is extracted from the code exactly, so they hold the same information, and the code is about 4× shorter (7.9M vs 33M characters on v6) and easier for Claude to read.
   - **Output** (structured outputs): `{"match": "yes" | "minor" | "major", "issues": [{"kind": "missing" | "extra" | "wrong", "what": "..."}]}`. `minor` is a small extra or missing detail; `major` means the diagram doesn't do what the description asks.
   - Runs through the Batch API and reuses the judge's batching and caching (`deep_mermaid/eval/judge.py`).
3. **Human check:** a person labels **every `major` flag** and ~25 `minor` flags as real or not.
4. **Report** (`docs/results/description_review.md`): per type, the rate of confirmed `major` mismatches with a 95% interval, and Claude's precision on each severity.
5. **Action:** confirmed `major` rows in train/val are **dropped**, published as **v8** with `review_flags.jsonl` (every flag, its reason and the action taken). Test is never changed: its flags are listed but kept. If nothing is dropped, there is no v8.
6. **Follow-up, only if needed:** if a type's confirmed `major` rate is above 5%, we propose a full review of that type in a separate PR.

**Cost (estimated):** ~800 input tokens per row (instructions ~600, cached; code median 330 characters; description ~45 tokens) and ~300 output tokens. For the 1,050 rows: about **$0.12** on Haiku 5.5 and **$2.40** on Sonnet 5.5, both on the Batch API.

## Out of scope
- Graph metrics (node/edge F1), issue #21
- Re-running the baseline on v7/v8. v7 changes no rows. v8 changes only train/val, so test scores stay comparable.

**Size:** Part A ~300 lines, Part B ~300 lines.

## Open questions for review
1. **One PR or two?** Part A unblocks PRs 5 and 6 right away. Part B needs a batch run and a human check, so it takes longer.
   - **Recommendation:** two code PRs (4a: v7, 4b: review and v8) under this one plan.
2. **Review model: Haiku 5.5 or Sonnet 5.5?** On the sample the cost is small either way (~$0.12 vs ~$2.40).
   - **Recommendation:** Sonnet 5.5. It's more reliable at spotting subtle mismatches, and the human check is cheaper when there are fewer false flags.
3. **Store `output_renamed` in the dataset, or compute it at load?** It costs one column, and computing it at load needs Node and ~1 minute per run.
   - **Recommendation:** store it.
4. **Sample size: 150 per type?** That puts the 95% interval on a type's mismatch rate within about ±4 points when the rate is around 5%.
   - **Recommendation:** 150 per type. Raise it only for a type whose interval is too wide to act on.
