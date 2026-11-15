# PR 6: Evaluate

Branch: `baseline/06-evaluate`, stacked on `baseline/05-train` (PR 5, #15, not merged yet) · Depends on: PRs 4, 5, 5a · Roadmap: [00-roadmap.md](00-roadmap.md)

## Goal
`scripts/evaluate.py` turns a trained checkpoint into the **baseline numbers** that later experiments are compared against:
- it generates for the whole test split and writes **`predictions.jsonl`** and **`metrics.json`**
- it reports test loss/perplexity, validity, type accuracy, BLEU, chrF, exact match and the LLM judge's scores, **overall and per diagram type**
- it logs everything to the **same W&B run** as the training

It also adds the small **human-agreement check** for the LLM judge, which PR 4 deferred because it needs real predictions.

## Scope
**In**
- `scripts/evaluate.py`, plus `deep_mermaid/evaluation.py` holding the logic, so it can be tested
- loading a checkpoint from a local `best/` folder **or** a W&B artifact reference
- running the PR 4 judge from `evaluate.py`, with the same cost guard as `scripts/judge.py`
- `scripts/agreement.py`: export a human-labelling sheet, then compute judge-vs-human agreement
- a README "Baseline results" section (a template now; filled in after the GPU run)

**Out**
- Training changes (PR 5) and judge changes (PR 4). The judge is used as-is.
- Beam search, and decoding sweeps such as temperature or top-p grids. `generation.*` overrides are enough for one-off comparisons.

## Facts this plan relies on
- **Test split** (cleaned dataset, `split_seed=0`): **934** examples. That's flowchart 530, sequenceDiagram 130, classDiagram 85, erDiagram 68, gantt 57, stateDiagram 50 and mindmap 14. Reference validity is 100%.
- **Generation speed:** with PR 5a's KV cache on MPS, a batch of 32 at the full 512 tokens took about 10 s, so the whole test split is about 5 minutes in the worst case on the Mac and much less on the GPU. In PR 5's overfit run, 32 examples took 7 s.
- **Checkpoints:** PR 5's `best/` has `model.safetensors`, `config.yaml` and `meta.json` (step, val loss, W&B `run_id`). `load_best()` rebuilds the model. The W&B artifact `model-<run_id>:best` contains the same folder.
- **Judge** (PR 4): `ClaudeJudge.judge(records)` takes `{id, text, ref, pred, diagram_type}` records, caches judgments, averages per `id` over repeated samples, and `summarize()` returns `{"overall", "per_type"}`, plus a `valid_only` view when given `pred_valid`. PR 4's estimate for a batch run on the test split is about $0.18–0.53 with Haiku 5.5.

## Design decisions to review
1. **What is evaluated.** By default `eval.split=test`, every example, decoded with `cfg.generation`: **T=1.0**, seed 0, `max_new_tokens=512`, KV cache, fp32 decoding (the same as PR 5's generation check).
   - **Seed:** sampling uses a CPU generator re-seeded per run, so the same checkpoint and config always give the same predictions.
   - **Multiple samples:** `generation.n_samples=k` draws k samples per prompt, with seeds `seed`…`seed+k-1`. Each sample is scored separately, and the reported numbers are the **mean over samples**, with the spread (min/max) recorded too.
   - **Greedy:** decoding is one override away (`generation.temperature=0`). Its results go to a separate output folder (decision 4), so the two never overwrite each other.
2. **Test loss/perplexity** is token-weighted, like PR 5's val loss, computed on the test split by running the real encoder (the cache only covers train/val).
3. **Metrics:**
   - **PR 4's `compute_metrics`:** BLEU, chrF, exact match, type accuracy with the confusion table, and validity from `validate_mermaid`.
   - **`ref_validity`**, which should be 100% on the cleaned data. Reporting it keeps the ceiling visible if the dataset ever changes.
   - **Missing Node** is an **error** here, unlike during training: final numbers without validity would be misleading. `--no-validate` explicitly skips it.
4. **Outputs:** `<ckpt run dir>/eval/<split>-<tag>/`, where the tag is `t1.0-s0` by default (temperature and seed), so greedy and sampled results sit side by side.
   - **`predictions.jsonl`:** one line per (example, sample) with `{id, sample, text, ref, pred, diagram_type, pred_type, valid, error, source}`. `scripts/judge.py --predictions` can read it directly (the judge ignores the extra keys).
   - **`metrics.json`:** the checkpoint (path, step, val loss, run id), split, n, generation settings, `loss`/`ppl`, `metrics` (overall, per_type, confusion), the per-sample spread, and `judge` once it has run.
   - **The console** gets the per-type table (`format_table`) and the judge table.
5. **The judge runs from `evaluate.py`, cost-guarded, on by default** (`eval.judge.enabled: true`).
   - **Cost guard:** it reuses `scripts/judge.py`'s logic. That gets moved into a small shared function, `run_judge(records, cfg, yes=False)`, which estimates cost, asks for `--yes` above `eval.judge.max_cost_usd` and returns the summary.
   - **Missing credentials:** a missing `ANTHROPIC_API_KEY` **skips the judge with a warning**. The other metrics are still written, and `scripts/judge.py --predictions …` can add judge scores later.
   - `--no-judge` skips it explicitly.
6. **Checkpoint input:** `--ckpt` accepts a local `best/` folder, or a W&B artifact reference such as `<entity>/deep-mermaid/model-<run_id>:best`. A reference is downloaded with `wandb.Api().artifact(ref).download()` into `outputs/artifacts/`, then loaded with `load_best()`. With no `--ckpt`, the most recent `outputs/baseline/*/best` is used, and the script says which one.
7. **W&B: results go into the training run's summary,** not into new steps.
   - **How:** `wandb.init(id=meta.run_id, resume="allow")`, then `run.summary.update({"test/loss": …, "test/validity": …, "test/<type>/bleu": …, "test/judge/overall": …})`.
   - **Also logged:** a `test/predictions` table (all 934 rows: type, prompt, reference, prediction, valid, judge overall).
   - **Why the summary:** the training run already logged up to step 10k. Writing summary fields avoids step-ordering problems, and makes the test numbers show up as columns in the W&B runs table, which is handy for comparing experiments.
   - **Opting out:** `--no-wandb`, or a checkpoint with no run id, skips W&B. Everything is still on disk.
8. **Human agreement for the judge** (deferred from PR 4), kept small:
   - **The sheet:** `scripts/agreement.py export --predictions … --n 49` samples 7 predictions per type, seeded. It writes `agreement_sheet.csv` with id, type, description, reference and prediction, plus empty `completeness / relations / type_fit / overall` columns (the judge's rubric, 1–5).
   - **Labelling:** teammates fill it in, ideally 2 people, to check that humans agree with each other too.
   - **Scoring:** `scripts/agreement.py score --sheet filled.csv --judgments …` prints PR 4's `agreement()` (Spearman, within-1, exact) per rubric field, and between the human raters.
   - **Decision rule from PR 4:** if `overall` agreement is poor (Spearman < 0.5 or within-1 < 80%), move the judge to `claude-sonnet-5-5` and re-check.
9. **Baseline results in the README:** a section with the per-type table, filled in once the GPU-trained checkpoint is evaluated. Implementation is tested on PR 5's `--overfit` checkpoint and the tiny model, so this PR doesn't wait for the GPU run. The numbers land in a follow-up commit.

## Files
```
deep_mermaid/evaluation.py        load_checkpoint(), generate_predictions(), evaluate()
deep_mermaid/eval/judge.py        (+ run_judge(): the cost-guarded run moved out of scripts/judge.py)
scripts/evaluate.py               CLI: --ckpt, --split, --no-judge, --no-wandb, --no-validate, --yes, --limit, overrides
scripts/judge.py                  (uses run_judge(); behavior unchanged)
scripts/agreement.py              export / score subcommands
tests/test_evaluation.py
tests/test_agreement_sheet.py
README.md                         (+ Evaluation section, + Baseline results template)
```

## Interfaces provided
```python
# deep_mermaid/evaluation.py
def load_checkpoint(ref: str | Path | None, device=None) -> tuple[MermaidSeq2Seq, Config, dict, Path]
    # local best/ dir, W&B artifact ref, or None -> latest outputs/baseline/*/best; returns (model, cfg, meta, ckpt_dir)
def generate_predictions(model, dataset, tokenizer, gen_cfg, *, batch_size=32, device=None) -> list[dict]
    # one record per (example, sample): {id, sample, text, ref, pred, diagram_type, source}
def evaluate(model, cfg, datasets, tokenizer, *, out_dir, validate=True, judge=True, yes=False,
             limit=None, device=None) -> dict     # writes predictions.jsonl + metrics.json, returns metrics

# deep_mermaid/eval/judge.py
def run_judge(records, cfg, *, yes=False, pred_valid=None) -> Optional[dict]
    # cost estimate + guard + judge + summarize; None if skipped (no credentials / over budget without yes)
```

## Tests (CPU, tiny model and FakeTokenizer, no network)
- **Predictions:**
  - one line per (example, sample), with the right fields
  - deterministic for a given seed, different across seeds
  - `n_samples=2` doubles the lines
  - greedy and sampled runs write to different tag folders
- **Metrics:**
  - on a memorized model (the PR 3 overfit fixture), exact match and type accuracy are 100%
  - `metrics.json` has `loss`/`ppl`, overall + per_type + confusion, and the generation settings
  - multi-sample means equal the average of per-sample `compute_metrics`
- **Validator:** missing Node raises, unless `validate=False`.
- **Judge:**
  - with a fake `Judge` injected, `run_judge` summaries land under `metrics["judge"]`
  - no credentials gives a warning and `judge` absent, with no crash
  - the cost guard stops when over budget without `yes`
  - `scripts/judge.py` still behaves the same, since its existing tests pass unchanged
- **Checkpoints:**
  - `load_checkpoint` handles a local dir, and picks the latest run when none is given
  - for a W&B reference, a fake `Api` returns a downloaded dir
- **W&B:** a fake run receives `summary.update` with `test/*` keys, and a table with one row per prediction. `--no-wandb` and a missing run id skip it.
- **Agreement:**
  - `export` writes the right columns and 7 rows per type, deterministically
  - `score` reads a filled sheet and matches `agreement()` per field
  - rows that aren't fully filled in are skipped with a count

## Acceptance criteria
- `pytest` passes.
- `python scripts/evaluate.py --ckpt <overfit run>/best --split val` runs end to end on the Mac and writes both files. On the overfit checkpoint's own 32 training examples, exact match is about 100%, which shows the path from checkpoint to metrics is correct.
- After the GPU training run: `python scripts/evaluate.py` produces the test-set numbers. They're recorded in the README and in the training run's W&B summary, and the judge runs in batch mode within the cost estimate.
- The agreement sheet is exported. Labelling it is human work, tracked separately and not blocking the merge.

## Stacking note
This branch starts from `baseline/05-train`, so the plan PR targets that branch. Once #15 merges into `main`, GitHub retargets this PR to `main` automatically when the PR 5 branch is deleted; otherwise I'll retarget it by hand.

## Review checklist
- [ ] OK with T=1.0, seed 0 and 1 sample as the reported setting, with `n_samples>1` averaged and greedy kept as a separate tagged run (decision 1)
- [ ] OK with missing Node being an error in final evaluation, unlike during training (decision 3)
- [ ] OK with the judge running from `evaluate.py` by default, behind the existing cost guard, and skipped with a warning when there are no credentials (decision 5)
- [ ] OK with test results going into the training run's W&B **summary**, not new steps (decision 7)
- [ ] OK with the human-agreement process: 49 stratified predictions, 2 raters, and the Sonnet switch rule (decision 8). **Teammate who owns the judge (PR 4): please weigh in.**
