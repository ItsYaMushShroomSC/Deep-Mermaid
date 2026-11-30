# Handoff: compare the v10 models with the blind v2 judge (SageMaker)

**Goal:** score five v10 models on the test split (1,750 rows) and put them in one table:
- the baseline
- four Part 1 runs, each turned into code by the renderer `part2-v10` (the full structure-aware model, PR 7)

**Where the time goes:** generating predictions takes hours on a laptop and minutes on a GPU. So generation runs as one SageMaker job, and scoring and the judge run on your machine.

Code: branch `structured/07-pipeline-eval-impl` (PR #49, stacked on #47). Plan: `docs/plans/structured/007-pipeline-eval.md`.

## What gets compared

| Name | What it is | W&B run (team `deep-mermer`) |
|---|---|---|
| `baseline-v10` | baseline, greedy | `baseline-v10` |
| `part1-v10-r2` | Part 1 run `r2` + renderer `part2-v10` | `part1-v10-r2` |
| `part1-v10-combined` | Part 1 run `combined` + `part2-v10` | `part1-v10-combined` |
| `part1-v10-combined2` | Part 1 run `combined2` + `part2-v10` | `part1-v10-combined2` |
| `part1-v10-relnce` | Part 1 run `relnce` + `part2-v10` | `part1-v10-relnce` |

- **Checkpoints:** the `best` model artifacts on W&B. The SageMaker job downloads them itself. The list lives in `JOBS` in `sagemaker_eval_entry.py`.
- **Vocab already checked:** all four Part 1 checkpoints use the same graph vocab as `part2-v10`.
- **Decoding:** every model is greedy (plan 007, decision 1).

## Before you start

- **AWS:** the access you already use for `launch_sagemaker.py`, i.e. role `SageMakerMermaidTrainingRole` and the secrets `mermaid/huggingface-token` and `mermaid/wandb-api-key` in `us-east-2`.
- **Locally:**
  - `pip install -r requirements.txt`
  - Node 22+ and `(cd tools/mermaid_validator && npm ci)`, for the validity check and ID renaming
  - `ant auth login` (or `ANTHROPIC_API_KEY`), for the judge
- `git checkout structured/07-pipeline-eval-impl`

## Step 1: generate predictions on the GPU (one SageMaker job)

```bash
python launch_sagemaker.py --entry sagemaker_eval_entry.py --job-name mermaid-eval-v10
# type "yes" at the prompt; the job runs on ml.g5.xlarge (about $1.4/hour)
```
- **What it runs:** `scripts/evaluate.py` for each of the five models with `--no-validate --no-judge --no-wandb`. The container has no Node, so scoring happens in step 2. Nothing is written to W&B.
- **One model only:** add `--hp only=baseline-v10` (comma-separated for several).
- **Quick test first:** `--hp limit=50` runs 50 rows per model, spread across types.
- **Progress:** SageMaker console → Training jobs → the job's CloudWatch logs. Each model prints `=== <name>`, then `=== <name>: exit 0 after N min`.
- **Output:** `s3://mermaid-training-445416042968-us-east-2-an/outputs/<job name>/output/model.tar.gz`, containing `eval/<name>/{predictions.jsonl, metrics.json}` and `eval/manifest.json`, which has each model's exit code and run time.

## Step 2: download and score (your machine, needs Node)

```bash
JOB=<job name printed by the launcher>
mkdir -p results/eval-v10 && cd results/eval-v10
aws s3 cp s3://mermaid-training-445416042968-us-east-2-an/outputs/$JOB/output/model.tar.gz . && tar xzf model.tar.gz
cat eval/manifest.json   # every exit_code should be 0
cd ../..
for r in baseline-v10 part1-v10-r2 part1-v10-combined part1-v10-combined2 part1-v10-relnce; do
  python scripts/evaluate.py --score results/eval-v10/eval/$r --no-judge
done
```
- **What `--score` does:** re-scores the saved predictions without generating again. It adds validity, then BLEU, chrF and exact match on renamed code (IDs → `n0, n1, …`, the headline numbers), and keeps the raw-code numbers under `metrics_raw`.
- **What it keeps:** generation settings, checkpoint info, the baseline's loss, and the pipeline-health counts from the GPU run.

## Step 3: the blind v2 judge on all five, in one batch

```bash
python scripts/blind_judge.py \
  --run baseline-v10=results/eval-v10/eval/baseline-v10/predictions.jsonl \
  --run part1-v10-r2=results/eval-v10/eval/part1-v10-r2/predictions.jsonl \
  --run part1-v10-combined=results/eval-v10/eval/part1-v10-combined/predictions.jsonl \
  --run part1-v10-combined2=results/eval-v10/eval/part1-v10-combined2/predictions.jsonl \
  --run part1-v10-relnce=results/eval-v10/eval/part1-v10-relnce/predictions.jsonl \
  --out-dir results/eval-v10/judge
```
- **Who gets judged:** the five models plus the dataset references, in one shuffled batch. The judge never sees a reference next to a prediction and can't tell the runs apart.
- **Cost check first:** the script prints a cost estimate. If it's above $2 it stops and asks you to re-run with `--yes`.
- **Expected cost: about $2.** That's ~21k calls to Haiku 5.5 at batch price, based on the token usage of the earlier v2 run. The worst case is about $9.
- **Time:** batch results usually come back within an hour. If interrupted, re-run the same command: it resumes the pending batch and only pays for calls not already cached (`outputs/judge_cache_v2`).
- **Quick test:** `--limit 70 --mode sync` judges 10 rows per type, for a few cents.

## Step 4: one table

```bash
python scripts/compare_runs.py \
  --run baseline-v10=results/eval-v10/eval/baseline-v10 \
  --run part1-v10-r2=results/eval-v10/eval/part1-v10-r2 \
  --run part1-v10-combined=results/eval-v10/eval/part1-v10-combined \
  --run part1-v10-combined2=results/eval-v10/eval/part1-v10-combined2 \
  --run part1-v10-relnce=results/eval-v10/eval/part1-v10-relnce \
  --judge-dir results/eval-v10/judge --out results/eval-v10/comparison.md
```

`comparison.md` has these tables, overall and per type, with cells in `--run` order:
- text metrics (renamed)
- rename rates
- judge means: all diagrams, and valid diagrams only
- pipeline health per full model: Part 1 type accuracy, graphs cut or unreadable
- appendix: raw-code metrics

## How to read it

- **Text metrics:** the four `part1-*` rows share the renderer, so differences between them come from Part 1.
- **Judge scores:** `prompt_adherence` (does it do what was asked), `readability` (duplicates, garbled labels; this is where Part 1's extra entities and edges show up), `logical_coherence` (graded from the diagram alone).
- **The `reference` column:** the dataset's own diagrams, the ceiling.
- **Gantt has only 40 test rows,** so its per-type numbers are noisy.

## If something goes wrong

| Symptom | Fix |
|---|---|
| A model's `exit_code` isn't 0 | Find `=== <name>` in the CloudWatch log for the traceback. Re-run just that model with `--hp only=<name>`. |
| `different graph vocabularies` | That Part 1 run was trained with another `vocab.yaml` than `part2-v10`. It needs a renderer trained on the same vocab. |
| `Mermaid validator unavailable` in step 2 | Install Node 22+ and run `npm ci` in `tools/mermaid_validator`. |
| Judge auth error | `ant auth login`, or set `ANTHROPIC_API_KEY`. |
| `Projected cost is above ...` | Check the number, then add `--yes`. |
