# Deep-Mermaid
Hierarchical Architecture for Text-to-Mermaid

The current milestone is a **baseline**: a frozen Qwen3-Embedding-0.6B encoder feeding a small Transformer decoder that is trained from scratch to generate Mermaid code from a text description. The full plan is in [docs/plans/00-roadmap.md](docs/plans/00-roadmap.md). Each PR has its own plan in [docs/plans/](docs/plans/).

## Setup
Requires Python 3.10+.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
wandb login            # once; training logs to Weights & Biases by default
pytest                 # run the test suite
```

### Dataset access
We train on [`Deep-Mermaid-SCJ/MermaidDatasetFixed`](https://huggingface.co/datasets/Deep-Mermaid-SCJ/MermaidDatasetFixed) (tag `v9`, pinned in `configs/baseline.yaml`): 18,037 text-to-Mermaid pairs for 7 diagram types, in which every diagram parses with Mermaid 12.3.0. It is a cleaned copy of `Celiadraw/text-to-mermaid` plus real rows from four more public datasets for the non-flowchart types. It stores each diagram's type in `diagram_type` and a train/val/test assignment in `split` (14,543 / 1,744 / 1,750). For the structure-aware model it also stores each row's gold graph (`graph`) and the code with IDs renamed to `n0, n1, …` (`output_renamed`). The split is group-aware: near-duplicate prompts or diagrams always share a split, so no test row has a near-copy in train. The repo is **private**, so to load it:
1. Join the `Deep-Mermaid-SCJ` organization on Hugging Face.
2. Create a **Read** token at huggingface.co/settings/tokens.
3. Run `hf auth login` (in the venv) and paste the token there. Don't paste it anywhere else.

How it was made, and how to rebuild and verify it: [scripts/clean_dataset/](scripts/clean_dataset/) (the cleaned Celiadraw rows) and [scripts/expand_dataset/](scripts/expand_dataset/) (the added sources, frozen split and prompt rewrites). v5 fixed 45 diagrams ([scripts/fix_graph_issues/](scripts/fix_graph_issues/)), v6 dropped 44 rows over the structure-aware model's size caps ([scripts/apply_caps/](scripts/apply_caps/)), v7 added the graph columns ([scripts/add_graphs/](scripts/add_graphs/)), and v8 fixed 594 diagrams that Mermaid reads differently from what the author meant ([scripts/fix_data_v8/](scripts/fix_data_v8/)). v9 fixed 111 ER diagrams with swallowed relations and dropped 5 rows, after a description review on a sample ([scripts/review_graphs/](scripts/review_graphs/), [results](docs/results/description_review.md)). Check any revision with [scripts/check_data/](scripts/check_data/).

### Evaluation tools
The Mermaid syntax validator needs Node ≥ 22.12:

```bash
(cd tools/mermaid_validator && npm ci)    # exact pinned mermaid + jsdom
python scripts/inspect_data.py --samples 0 --validate   # reference validity per split and type (100% on the cleaned data)
```

The LLM judge (Claude Haiku 5.5 by default; see `eval.judge` in the config) needs Anthropic credentials: set `ANTHROPIC_API_KEY`, or run `ant auth login`. A dry run on 10 references costs about 1¢:

```bash
python scripts/judge.py --refs-as-preds --split val --limit 10 --mode sync
```

Full runs default to the Message Batches API (half price, usually done within an hour) and cache every judgment in `outputs/judge_cache/`, so re-runs only pay for what changed. `pytest -m paid` runs the one live judge test (< 1¢).

**Blind judge (v2), the one we report.** `scripts/blind_judge.py` never shows the judge the dataset reference. It sends the diagrams from both runs (reference and model) in one shuffled batch under opaque ids, so the judge can't tell which run a diagram came from. Each diagram gets three 1–5 scores:
- `prompt_adherence` and `readability`, graded from the request + the diagram
- `logical_coherence`, graded from the diagram alone

Diagram type isn't judged. Empty diagrams score 1 without a call. Judgments are cached in `outputs/judge_cache_v2/` and keyed only on what the judge sees, so the same diagram from any run is judged once.

```bash
python scripts/blind_judge.py --predictions <eval dir>/predictions.jsonl --out-dir results/judge-v2/test --limit 14 --mode sync  # dry run
python scripts/blind_judge.py --predictions <eval dir>/predictions.jsonl --out-dir results/judge-v2/test                       # full run
```

Inspect the dataset (drops, per-type split counts, token lengths, samples):

```bash
python scripts/inspect_data.py --config configs/baseline.yaml --samples 1
```

## Training
```bash
python scripts/train.py --overfit 32          # sanity check first: should print OVERFIT PASS
python scripts/train.py                       # full run: configs/baseline.yaml, 10k steps
python scripts/train.py train.batch_size=32 train.lr=2e-4    # any config value can be overridden
python scripts/train.py --resume outputs/baseline/<run>      # continue a run that stopped
```
- **Run length:** every run trains for the full `train.max_steps`; there's no early stopping. Val loss/perplexity is computed every `eval_every` steps, and `best/` keeps the checkpoint with the lowest val loss.
- **Generation check:** every `gen_eval_every` steps, 200 fixed val examples are generated and scored (validity, type accuracy, BLEU, chrF, exact match) overall and per type.
- **Encoder cache:** the frozen encoder's outputs for train/val are computed once and cached in `outputs/encoder_cache/`, which is about 30% faster per step. `train.cache_encoder=false` turns it off.
- **Outputs:** `outputs/baseline/<run>/` holds `config.yaml`, `best/` (the weights PR 6 evaluates), and `last/` (the resume state).
- **W&B:**
  - The best model is uploaded as artifact `model-<run id>` at most every `wandb.upload_every` steps, plus once at the end. Older versions are deleted when the run finishes.
  - If a run was killed before uploading, `python scripts/train.py --upload-only outputs/baseline/<run>` uploads `best/`.
- **Without W&B:** pass `train.log_with=tensorboard` or `train.log_with=none`. You can also set `WANDB_MODE=offline` and sync the runs later.
- **Multi-GPU:** `accelerate launch scripts/train.py ...` should work, but it's untested.
- **On a Mac (MPS):** add `train.batch_size=4`. The output layer scores all ~152k vocabulary tokens for every target token, so batch 16 needs about 15 GB of GPU memory and swaps on an 18 GB Mac (batch 4 needs about 6.5 GB). bf16 doesn't take effect on MPS. Real training runs belong on the GPU.

## Evaluation
```bash
python scripts/evaluate.py                                  # newest outputs/baseline/*/best on the test split
python scripts/evaluate.py --ckpt outputs/baseline/<run>/best
python scripts/evaluate.py --ckpt <entity>/deep-mermaid/model-<run_id>:best   # a W&B model artifact
python scripts/evaluate.py generation.temperature=0         # greedy (saved in its own folder)
python scripts/evaluate.py --limit 50 --no-judge --no-wandb # quick check
```
- **What it does:** generates for every example in the split (T=1.0, seed 0, KV cache) and reports the following, overall and per diagram type:
  - test loss/perplexity
  - syntax validity (and reference validity, the ceiling)
  - type accuracy, with a confusion table
  - BLEU, chrF and exact match, on **renamed code**: every prediction goes through `canonicalize_ids` (IDs → `n0, n1, …`, styling and notes removed) and is compared with the dataset's renamed reference (`output_renamed`)
    - Predictions that can't be renamed (mostly invalid code) are scored as written.
    - `metrics.json` reports the rename rate under `rename`, and the raw-code numbers under `metrics_raw`.
  - the LLM judge's four 1–5 scores
- **Outputs:** written to `<run>/eval/<split>-<tag>/`: `predictions.jsonl`, `metrics.json` and `judgments.json`. The tag encodes the decoding setup, e.g. `t1.0-s0`.
- **Requirements:**
  - The Node validator (see Evaluation tools). It's required here; `--no-validate` skips it explicitly.
  - The LLM judge runs behind its cost guard. Without Anthropic credentials it's skipped with a warning; add it later with `python scripts/judge.py --predictions <eval dir>/predictions.jsonl`.
- **W&B:** results go into the **training run's W&B summary** as `test/*` keys, plus a `test/predictions` table. `--no-wandb` skips this.
- **Multiple samples:** `generation.n_samples=k` averages metrics over k samples per prompt and records the spread.

**Full structure-aware model vs. the baseline** ([plan 007](docs/plans/structured/007-pipeline-eval.md)):
```bash
# 1. both models on the same test rows, greedy
python scripts/evaluate.py --ckpt outputs/baseline/<run>/best generation.temperature=0 --no-judge
python scripts/evaluate.py --part1 outputs/part1/<run>/best --part2 outputs/part2/<run>/best --no-judge
# 2. the blind v2 judge on both, in one batch
python scripts/blind_judge.py --run baseline=outputs/baseline/<run>/eval/test-t0.0-s0/predictions.jsonl \
    --run structured=outputs/pipeline/<p1>+<p2>/eval/test-t0.0-s0/predictions.jsonl \
    --out-dir results/structured-vs-baseline/test
# 3. one table
python scripts/compare_runs.py --run baseline=outputs/baseline/<run>/eval/test-t0.0-s0 \
    --run structured=outputs/pipeline/<p1>+<p2>/eval/test-t0.0-s0 \
    --judge-dir results/structured-vs-baseline/test --out results/structured-vs-baseline/test/comparison.md
```
- **What `--part1/--part2` does:** Part 1 predicts a graph for each description, using its own predicted type (`--gold-type` is for debugging only). Part 2 renders that graph to code, greedy by default (`part2.temperature`).
- **The checkpoints must fit together:** they need the same graph vocab and the same tokenizer, or the run stops with an error.
- **Nothing is dropped:**
  - Graphs over `part2.max_graph_len` are cut at that length.
  - Graphs the renderer can't read become empty code, which scores as invalid.
  - `metrics.json` counts both under `pipeline`, along with Part 1's type accuracy.
- **Outputs:** written to `outputs/pipeline/<part1 run>+<part2 run>/eval/<split>-<tag>/`. Each prediction also stores its predicted graph (`graph`, `graph_status`) for later analysis (issue #21).
- **W&B:** results go to a new run (job type `eval-pipeline`) that names both checkpoints.
- **Checkpoint names:** `--ckpt`, `--part1` and `--part2` also take W&B artifact names (`<entity>/deep-mermaid/model-<run_id>:best`). The checkpoint is downloaded first.
- **On a GPU machine without Node** (e.g. SageMaker):
  - Generate with `--no-validate --out-dir <dir>`.
  - Then score where Node is installed with `python scripts/evaluate.py --score <dir> --no-judge`. This re-scores the saved predictions without generating again.
  - Step-by-step guide for the v10 comparison: [docs/handoff/structured-eval-sagemaker.md](docs/handoff/structured-eval-sagemaker.md), which uses `launch_sagemaker.py --entry sagemaker_eval_entry.py`.

**Ablations** ([plan 008](docs/plans/structured/008-ablations.md)). Each one is a config under `configs/ablations/` (it inherits `part1.yaml` or `part2.yaml` through `base:`) or an `evaluate.py` option:
```bash
# A1: renderer reads graph + description (reuses the main Part 1)
python scripts/train.py --config configs/ablations/a1_desc.yaml
python scripts/evaluate.py --part1 outputs/part1/<run>/best --part2 outputs/part2-a1-desc/<run>/best --no-judge
python scripts/evaluate.py --part1 ... --part2 outputs/part2-a1-desc/<run>/best --graphs empty --no-judge  # ignores the graph?
# A2: rule-based renderer instead of Part 2 (no training); --graphs gold is its upper bound
python scripts/evaluate.py --part1 outputs/part1/<run>/best --part2 rule --no-judge
python scripts/evaluate.py --part1 outputs/part1/<run>/best --part2 rule --graphs gold --no-judge
# A3: no edges: Part 1 predicts entities only, the renderer reads entities + description
python scripts/train.py --config configs/ablations/a3_part1_noedge.yaml
python scripts/train.py --config configs/ablations/a3_part2_noedge.yaml
python scripts/evaluate.py --part1 outputs/part1-a3-noedge/<run>/best --part2 outputs/part2-a3-noedge/<run>/best --no-judge
```
Then one blind-judge batch and one `compare_runs.py` table over all runs, as above. On SageMaker: `python launch_sagemaker.py --config configs/ablations/a1_desc.yaml`.

**Checking the judge against humans:**
```bash
python scripts/agreement.py export --predictions <eval dir>/predictions.jsonl --out agreement_sheet.csv
# each rater fills completeness / relations / type_fit / overall (1-5) in their own copy, then:
python scripts/agreement.py score --judgments <eval dir>/judgments.json --sheet rater1.csv --sheet rater2.csv
```
If the judge's `overall` agreement is poor (Spearman < 0.5 or within-1 < 80%), switch `eval.judge.model` to `claude-sonnet-5-5` and re-check.

## Baseline results
_To be filled in from the GPU-trained baseline:_ `python scripts/evaluate.py --ckpt <best>` on the v6 test split (1,750 examples), T=1.0, seed 0. Train on v4 or later first: models trained on v2 or v3 have seen some of these test rows.

| Type | n | Validity | Type acc | BLEU | chrF | EM | Judge overall (1–5) |
|---|---|---|---|---|---|---|---|
| flowchart | 530 | | | | | | |
| sequenceDiagram | 385 | | | | | | |
| classDiagram | 289 | | | | | | |
| stateDiagram | 258 | | | | | | |
| erDiagram | 137 | | | | | | |
| mindmap | 111 | | | | | | |
| gantt | 40 | | | | | | |
| **overall** | **1,750** | | | | | | |

Test loss / perplexity: _tbd_ · Checkpoint: _tbd_ (W&B run, step, val loss)

## Graph tools (structure-aware model)
Code ↔ typed graph for all 7 diagram types, using Mermaid's own parser (plans: [flowchart, state, mindmap](docs/plans/structured/002-graph-tooling-a.md); [sequence, class, ER, gantt](docs/plans/structured/003-graph-tooling-b.md)). They need the same Node setup as the validator.

```python
from deep_mermaid.graph import extract_graphs, render, canonicalize_ids
[r] = extract_graphs(["flowchart TD\n  A[Start] --> B{Ok?}"])   # r.graph, r.dropped (what the graph can't express)
render(r.graph)                    # rule-based graph -> code, IDs n0, n1, ... in canonical order
canonicalize_ids([code])[0].code   # reference code with hidden IDs renamed and styling/notes removed (verified)
```

```bash
python scripts/graph_roundtrip.py            # extract -> render -> extract on every reference; per-type report
python scripts/build_graph_vocab.py          # rebuilds deep_mermaid/graph/vocab.yaml from the train split
```

## Config
All settings live in [configs/baseline.yaml](configs/baseline.yaml). Any value can be overridden from the command line with dotted keys:

```python
from deep_mermaid.config import load_config
cfg = load_config("configs/baseline.yaml", ["train.lr=1e-4", "model.n_layers=4"])
```

Unknown keys raise an error, so typos fail fast.

## Repo layout
```
configs/            experiment configs (YAML)
deep_mermaid/
  config.py         typed config + YAML loading + CLI overrides
  contracts.py      shared data contract (Example, Batch)
  utils.py          seeding and small helpers
  data/             dataset loading, preprocessing, collate     (PR 2)
  modeling/         encoder, decoder, seq2seq                   (PR 3)
  eval/             metrics, Mermaid syntax validation, LLM judge (PR 4)
  training/         loop, val/generation eval, checkpoints, encoder cache (PR 5)
  evaluation.py     final test-set evaluation (PR 6); renamed-code metrics (structured PR 7)
  pipeline.py       full structure-aware model: Part 1 -> Part 2 (structured PR 7)
  graph/            graph schema, extraction, renderer, canonical order, vocab (structured PR 2)
scripts/            train / evaluate / compare_runs / agreement / inspect / judge / graph entry points
tools/              mermaid_validator (Node, pinned mermaid): validate.mjs, extract.mjs
tests/              pytest suite
docs/plans/         roadmap and per-PR plans
```

Model code lives in `modeling/`, not `models/`, because `.gitignore` excludes `models/` (that name is reserved for weight files).
