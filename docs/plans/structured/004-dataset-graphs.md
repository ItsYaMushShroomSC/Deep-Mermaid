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

## Part B: description ↔ graph review (§4a)
1. **Claude review** (`scripts/review_graphs/`): for each row, Claude sees the **description and the code** and **flags** mismatches with a reason and a severity. It never rewrites code, which would bias the data toward Claude's style.
   - **Why the code and not the graph JSON:** the graph is extracted from the code exactly, so they hold the same information, and the code is about 4× shorter (7.9M vs 33M characters on v6) and easier for Claude to read.
   - **Output** (structured outputs): `{"match": "yes" | "minor" | "major", "issues": [{"kind": "missing" | "extra" | "wrong", "what": "..."}]}`. `minor` is a small extra or missing detail; `major` means the diagram doesn't do what the description asks.
   - Runs through the Batch API and reuses the judge's batching and caching (`deep_mermaid/eval/judge.py`).
2. **Human check:** a person labels ~50 `major` and ~25 `minor` flags as real or not, which measures each severity's precision.
3. **Action, in train/val only:** `major` flags are **dropped** if their precision is ≥ 80%. Otherwise only the human-confirmed ones are dropped. `minor` flags are kept and counted. Test is never changed: its flags are listed but kept.
4. **Publish as v8**, with `review_flags.jsonl` (every flag, reason and the action taken) in the dataset repo.

**Cost (estimated):** ~800 input tokens per row (instructions ~600, cached; code median 330 characters; description ~45 tokens) and ~300 output tokens. Haiku 5.5 batch: **~$2** for all rows. Sonnet 5.5 batch: ~$40.

## Out of scope
- Graph metrics (node/edge F1), issue #21
- Re-running the baseline on v7/v8. v7 changes no rows. v8 changes only train/val, so test scores stay comparable.

**Size:** Part A ~300 lines, Part B ~350 lines.

## Open questions for review
1. **One PR or two?** Part A unblocks PRs 5 and 6 right away. Part B needs a batch run and a human check, so it takes longer.
   - **Recommendation:** two code PRs (4a: v7, 4b: review and v8) under this one plan.
2. **Review model: Haiku 5.5 (~$2) or Sonnet 5.5 (~$40)?**
   - **Recommendation:** Haiku 5.5, then check its precision with the 50+25 human labels. Re-run on Sonnet 5.5 only if `major` precision is under 80%.
3. **Store `output_renamed` in the dataset, or compute it at load?** It costs one column, and computing it at load needs Node and ~1 minute per run.
   - **Recommendation:** store it.
4. **Review train/val only, or test too?** Test isn't changed either way. Reviewing it costs ~10% more and shows how noisy test is.
   - **Recommendation:** review all splits and report the test flag rate next to the results.
