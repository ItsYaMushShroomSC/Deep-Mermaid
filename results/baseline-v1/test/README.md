# baseline-v1: test-split predictions and LLM-judge scores

| File | What it is |
|---|---|
| `predictions.jsonl` | The 934 test predictions `evaluate.py` logged to W&B (`test/predictions` table of run `deep-mermer/deep-mermaid/mermaid-gpu-smoke-2026-11-16-05-27-15-193-23ek1b-algo-1`), one per line: `id`, `text`, `ref`, `pred`, `diagram_type`, `sample`, `valid`, `source`. |
| `judgments.json` | Output of `scripts/judge.py --out`: the per-type `summary` (all predictions and valid-only) plus one judgment per prediction, in the same order: four 1–5 scores and the judge's `reasons`. |

## Where the predictions come from
- **Checkpoint:** W&B artifact `model-mermaid-gpu-smoke-2026-11-16-05-27-15-193-23ek1b-algo-1:best`, which is step 6,500 of 10,000 with val loss 0.698.
- **Decoding:** T=1.0, seed 0, 1 sample. That's the reported setting.
- **Data:** the test split of `Deep-Mermaid-SCJ/MermaidDatasetFixed`. This file contains its test prompts and references, so keep it within the team.

## How the judge was run
- **Model:** Claude Haiku 5.5 at medium effort, in batch mode, with prompt version `v1`. The run was on 2026-11-19 and cost $0.11 in total, about 1,760 input and 140 output tokens per judgment.
- **Inputs:** it judged the logged predictions as they are, with nothing regenerated.
- **Failures:** one sequence-diagram judgment returned unparseable output (`error: "parse"`), so the means cover 933 predictions.

| | Completeness | Relations | Type fit | Overall |
|---|---|---|---|---|
| All 933 predictions | 2.79 | 2.62 | 4.51 | **2.46** |
| Valid only (790) | 2.92 | 2.80 | 4.61 | **2.62** |

The per-type breakdown is in the repo README under "Baseline results", and in `judgments.json`.

## Reproduce or extend
```bash
python scripts/wandb_eval.py fetch-predictions --run deep-mermer/deep-mermaid/<run_id> --out predictions.jsonl
python scripts/judge.py --predictions predictions.jsonl --out judgments.json
# add test/judge/* to the run's W&B summary; needs permission to update the run (its owner or a team admin)
python scripts/wandb_eval.py log-judge --run deep-mermer/deep-mermaid/<run_id> \
    --predictions predictions.jsonl --judgments judgments.json
```

These judge scores were added to the run on 2026-11-19 with `log-judge`. They're the `test/judge/*` summary keys, plus the `judge_overall` column in `test/predictions` (table version `v1`). `log-judge` needs permission to update the run.
