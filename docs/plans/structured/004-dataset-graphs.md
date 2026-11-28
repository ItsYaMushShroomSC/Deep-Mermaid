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
> **Updated 2026-11-28 ([004b-data-checks.md](004b-data-checks.md)):** this is now **PR 4c**, run after PR 4b's rule fixes (v8), and it publishes **v9**. Claude sees `render(graph)` instead of the raw code (step 2).

**Decided (2026-11-27): review a subsample, not every row.** The goal is to measure how often a description and its code disagree, per type, and to remove the bad rows we find. Cleaning the whole dataset is not a goal.

1. **Sample:** 150 rows per type (1,050 in total), stratified by split in proportion to its size, with a fixed seed. Gantt has only 78 val/test rows, so every split keeps at least 10 rows per type.
2. **Claude review** (`scripts/review_graphs/`): for each sampled row, Claude sees the **description and `render(graph)`**, the code re-drawn from what Mermaid parsed, and **flags** mismatches with a reason and a severity. It never rewrites code, which would bias the data toward Claude's style.
   - **Why `render(graph)` and not the raw code (changed 2026-11-28):** raw code can look right but parse differently. On `Idle --> Select Product`, Claude would read the state the author meant, while Mermaid makes a state `Select`. `render(graph)` shows what Mermaid actually read.
   - **Why not the graph JSON:** the rendered code holds the same information and is about 4× shorter.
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

## Decisions (2026-11-27)
1. **Two code PRs under this plan:** 4a publishes v7 (graph columns) so PRs 5 and 6 can start, and 4b runs the review and publishes v8.
2. **Review model: Sonnet 5.5** (~$2.40 on the sample). It's more reliable at spotting subtle mismatches, so the human check sees fewer false flags.
3. **`output_renamed` is stored in the dataset**, not computed at load.
4. **150 rows per type** (1,050 in total), which puts the mismatch rate within about ±4 points around 5%.

## Outcome of Part B (PR 4c, v9, 2026-11-28)
- **Reviewers:** 7 Claude Haiku 5.5 agents in Claude Code, one per type, instead of the API (to keep it free). **Checker:** one Claude Opus 5.5 agent instead of a person. Both changes were decided 2026-11-28; the report states them.
- **6 confirmed majors (all train).** Every type is under 5%, so no full review follows. Reviewer precision: 6 of 10 majors, 23 of 25 minors.
- **The review found a parse problem the rule checks missed:** unclosed ER label quotes swallow the next relation. 113 ER rows had it. A new `swallowed_line` check catches it, and v9 fixes 111 of them (2 dropped).
- **v9:** 18,037 rows (14,543 / 1,744 / 1,750). Results: [docs/results/description_review.md](../../results/description_review.md).
