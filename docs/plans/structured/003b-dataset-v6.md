# Structured PR 3b: Dataset v6 (drop rows over the Part 1 caps)

Branch: `structured/03b-dataset-v6` · Depends on: PR 3 (merged) · Architecture: [00-architecture.md](00-architecture.md) §2, §5 · Next: PR 4 (graph column)

## Goal
Remove the rows that break Part 1's caps from the dataset itself, and publish the result as **v6**. Every model (baseline, Part 1, Part 2) then trains and tests on the same rows, and PR 5's loader needs no skip logic.

This replaces two decisions from 2026-11-24 (architecture §2, §5):

| Cap | Before | After |
|---|---|---|
| > 48 entities | Rows kept; Part 1 skips them at load | **Row dropped** |
| Label > 16 Qwen tokens | Label cut at 16 | **Row dropped** |
| Free-text attr > 64 Qwen tokens | Attr cut at 64 | **Row dropped** |

The caps themselves don't change. Dropping is better than cutting because a cut label no longer matches the gold code.

## Facts (measured on v5, all 18,094 rows)
- **44 rows (0.24%) break at least one cap.** Every row extracts a graph.

| Cap | Rows | Where |
|---|---|---|
| > 48 entities | 20 | all mindmap, all train |
| label > 16 tokens | 22 | sequence 15 (2 in test), ER 4, state 2, flowchart 1 |
| free-text > 64 tokens | 2 | class 1 (train), gantt 1 (val) |

- **The `split` column is frozen (v4)**, so dropping rows does not move any other row between train, val and test.
- **The current baseline results** (`baseline/07-test-results`) use the old pre-v3 dataset (`46b029c`). The baseline has to be re-run on the new data anyway, so v6 breaks no comparison.

## Steps
1. **`deep_mermaid/graph/caps.py`:** the three caps and `over_caps(graph, tokenizer) -> list[str]` (which caps a graph breaks). `graph_roundtrip.py` imports its caps from here, and PR 5 will too.
2. **`scripts/apply_caps/drop.py`** (same layout as `scripts/fix_graph_issues/`): load v5 → extract graphs → drop over-cap rows → write `dropped_rows.jsonl` (id, type, split, reasons) → check → `--upload` publishes tag **v6**.
   - **Checks:** the drop count matches the table above, the remaining rows and their `split` values are unchanged, and every row left passes `over_caps`.
3. **Config:** `revision:` in `configs/baseline.yaml` → v6.
4. **Docs:** architecture §2 and §5 say "dropped from the dataset (v6)" instead of "skipped at load" and "cut at the cap". README dataset counts updated.
5. **Tests:** `over_caps` on small graphs at each boundary (48/49 entities, 16/17 tokens, 64/65 tokens).

**Size:** ~200 lines.

## Out of scope
- The `graph` column and the description↔graph review (PR 4)
- Re-running the baseline on v6 (done when the baseline is retrained on the new data)

## Decisions (2026-11-27)
1. **Entity cap stays at 48.** The 20 mindmaps with 49–77 entities are dropped (all train, about 2% of mindmaps). Part 1 keeps N = 60 with 12 spare query slots.
2. **Over-cap rows are dropped from every split, test included.** That removes 2 sequence test rows (long labels), leaving 1,750 test rows. Keeping them would test inputs Part 1 can't represent.
