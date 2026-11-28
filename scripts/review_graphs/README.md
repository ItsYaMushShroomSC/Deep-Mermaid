# Description review on a sample (structured PR 4c)

[Plan 004, Part B](../../docs/plans/structured/004-dataset-graphs.md): measure how often a row's diagram doesn't match its description, per type, and drop the confirmed bad rows from train/val. Test is never changed.

**What Claude sees:** the description and **`render(graph)`**, the diagram re-drawn from what Mermaid parsed. On the raw code Claude would read `Select Product` the way the author meant it, while Mermaid makes a state `Select` (fixed in v8, but the same applies to anything no rule catches). Claude flags issues and gives a verdict, `yes`, `minor` or `major` (rubric in [`deep_mermaid/eval/review_prompt.py`](../../deep_mermaid/eval/review_prompt.py)). It never rewrites code.

| Step | Command | Output (in `outputs/review_graphs/`) |
|---|---|---|
| 1. Sample 150 rows per type (1,050), stratified by split (≥ 10 val and 10 test per type), seed 0, from v8 | `review.py sample` | `sample.jsonl` |
| 2a. Claude review through the API: Sonnet 5.5, effort medium, Batch API. `--dry-run 10` reviews 10 rows synchronously first and prints the real cost. | `review.py run` | `reviews.jsonl` |
| 2b. **Or, with no API cost:** Claude Code agents, one per type, each reviewing `chunks/<type>.jsonl` with the same rubric and writing `agent_out/<type>.jsonl`. `import` checks every answer against the sample and the schema. | `review.py chunks`, then agents, then `review.py import` | `reviews.jsonl` |
| 3. Build the sheet a person checks: every `major` flag and 25 `minor` flags | `review.py sheet` | `check_sheet.csv` |
| 4. **A person fills the `real` column** with `yes` (the diagram really doesn't match) or `no` | (Excel or similar) | `check_sheet.csv` |
| 5. Report per type: confirmed `major` rate with a 95% Wilson interval, and Claude's precision per severity | `review.py report` | `docs/results/description_review.md` |
| 6. Fix rows with a swallowed line (ER label quotes, found by this review), drop confirmed `major` rows in train/val that no rule fixed, and publish v9 with `review_flags.jsonl`, `data_fixes_v9.jsonl` and `dropped_v9.jsonl` | `review.py apply [--upload]` | `v9/` |

- **Batching and caching** reuse `ClaudeJudge` from the LLM judge, through a `JudgeTask` (the review's prompt, schema and result type). Reviews are cached by prompt version, row and diagram, so a re-run only pays for what is new. An interrupted batch is resumed, not paid for twice.
- **Used for v9 (decided 2026-11-28): 2b, with 7 Claude Haiku 5.5 agents** (one per type, 150 rows each), to keep it cheap. Their prompt is the rubric in `review_prompt.py` plus the output format. The human check measures how often their flags are right, so the choice of reviewer doesn't change how the results are read.
- **Cost of 2a:** estimated at ~$2.40 for the 1,050 rows on Sonnet 5.5 with the Batch API (plan 004). `--dry-run` measures the real cost per row. `run` stops if the projection is above `--max-usd` (default $5) unless `--yes` is given.
- **Credentials:** `ANTHROPIC_API_KEY`, or an `ant auth login` profile.
- **Used for v9: the check was done by one Claude Opus 5.5 agent, not a person** (decided 2026-11-28). It is a stronger and different model than the reviewers, so its precision figures are model-on-model agreement. The report says so (`report --reviewer ... --checker ...`).
- **Result:** [docs/results/description_review.md](../../docs/results/description_review.md). 6 confirmed majors, all train. 3 of them were an ER parse problem, which led to the `swallowed_line` check and a rule fixing 111 of 113 rows. v9 has 18,037 rows, and test is unchanged.
- **Follow-up rule:** a type whose confirmed `major` rate is above 5% gets a full review in a separate PR.

```bash
python scripts/review_graphs/review.py sample
python scripts/review_graphs/review.py run --dry-run 10
python scripts/review_graphs/review.py run
python scripts/review_graphs/review.py sheet
# fill `real` in outputs/review_graphs/check_sheet.csv
python scripts/review_graphs/review.py report
python scripts/review_graphs/review.py apply --upload
```
