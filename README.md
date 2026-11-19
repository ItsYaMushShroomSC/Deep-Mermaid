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
We train on [`Deep-Mermaid-SCJ/MermaidDatasetFixed`](https://huggingface.co/datasets/Deep-Mermaid-SCJ/MermaidDatasetFixed), a cleaned copy of `Celiadraw/text-to-mermaid` in which every diagram parses with Mermaid 12.3.0. It also stores each diagram's type in a `diagram_type` column. The repo is **private**, so to load it:
1. Join the `Deep-Mermaid-SCJ` organization on Hugging Face.
2. Create a **Read** token at huggingface.co/settings/tokens.
3. Run `hf auth login` (in the venv) and paste the token there. Don't paste it anywhere else.

How the copy was made, and how to rebuild and verify it: [scripts/clean_dataset/](scripts/clean_dataset/).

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
  - BLEU, chrF and exact match
  - the LLM judge's four 1–5 scores
- **Outputs:** written to `<run>/eval/<split>-<tag>/`: `predictions.jsonl`, `metrics.json` and `judgments.json`. The tag encodes the decoding setup, e.g. `t1.0-s0`.
- **Requirements:**
  - The Node validator (see Evaluation tools). It's required here; `--no-validate` skips it explicitly.
  - The LLM judge runs behind its cost guard. Without Anthropic credentials it's skipped with a warning; add it later with `python scripts/judge.py --predictions <eval dir>/predictions.jsonl`.
- **W&B:** results go into the **training run's W&B summary** as `test/*` keys, plus a `test/predictions` table. `--no-wandb` skips this.
- **Multiple samples:** `generation.n_samples=k` averages metrics over k samples per prompt and records the spread.

**Checking the judge against humans:**
```bash
python scripts/agreement.py export --predictions <eval dir>/predictions.jsonl --out agreement_sheet.csv
# each rater fills completeness / relations / type_fit / overall (1-5) in their own copy, then:
python scripts/agreement.py score --judgments <eval dir>/judgments.json --sheet rater1.csv --sheet rater2.csv
```
If the judge's `overall` agreement is poor (Spearman < 0.5 or within-1 < 80%), switch `eval.judge.model` to `claude-sonnet-5-5` and re-check.

## Baseline results
`baseline-v1` on the test split (934 examples), T=1.0, seed 0, 1 sample. Every reference is valid Mermaid (cleaned dataset), so reference validity is 100% for every type.

| Type | n | Validity | Type acc | BLEU | chrF | EM | Judge overall (1–5) |
|---|---|---|---|---|---|---|---|
| flowchart | 530 | 84.9% | 100.0% | 67.1 | 68.3 | 8.3% | 2.71 |
| sequenceDiagram | 130 | 91.5% | 99.2% | 50.0 | 69.4 | 0.0% | 2.26* |
| classDiagram | 85 | 75.3% | 98.8% | 59.4 | 70.2 | 0.0% | 1.69 |
| erDiagram | 68 | 69.1% | 100.0% | 56.9 | 68.1 | 0.0% | 1.96 |
| gantt | 57 | 93.0% | 100.0% | 71.0 | 82.2 | 1.8% | 2.82 |
| stateDiagram | 50 | 96.0% | 100.0% | 49.1 | 64.2 | 0.0% | 2.06 |
| mindmap | 14 | 71.4% | 100.0% | 19.5 | 46.6 | 0.0% | 1.71 |
| **overall** | **934** | **84.7%** | **99.8%** | **61.8** | **69.2** | **4.8%** | **2.46*** |

\* One sequence-diagram judgment returned unparseable output and is excluded, so the judge means are over 933 predictions.

- **Test loss / perplexity:** 0.772 / 2.16
- **Checkpoint:** W&B artifact `deep-mermer/deep-mermaid/model-mermaid-gpu-smoke-2026-11-16-05-27-15-193-23ek1b-algo-1:best`. That's step 6,500 of 10,000, with val loss 0.698.
- **Judge:** Claude Haiku 5.5, medium effort, batch mode, prompt `v1`. It scored the exact predictions logged to the run's `test/predictions` W&B table, for $0.11 total.
  - **Other judge scores (all predictions):** completeness 2.79, relations 2.62, type fit 4.51.
  - **Valid predictions only (790):** overall 2.62.
  - **Per-example results:** the predictions and every judgment, with the judge's reasons, are in [results/baseline-v1/test/](results/baseline-v1/test/). That folder's README explains how to reproduce them with `scripts/wandb_eval.py` and `scripts/judge.py`.
  - **On W&B:** the judge scores are in the run's summary as `test/judge/*`, and the `test/predictions` table now has a `judge_overall` column. Both were added with `scripts/wandb_eval.py log-judge`.

**Reading the numbers:**
- The model almost always picks the right diagram type, but the content is often wrong. Relations are weakest: 1.58 for class diagrams and 1.90 for ER, on the 1–5 scale.
- Overlap metrics overstate quality. A common failure is garbled words ("Litity Assessment", "Car Rental Rental Rental Rental Service"). These still share most characters with the reference, so they score well on BLEU and chrF but low with the judge.
- Sampling at T=1.0 likely contributes to the garbling. A greedy run (`generation.temperature=0`) would show how much.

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
  evaluation.py     final test-set evaluation (PR 6)
scripts/            train / evaluate / agreement / inspect / judge / wandb_eval entry points (PRs 2, 4, 5, 6)
tools/              mermaid_validator (Node, pinned mermaid)    (PR 4)
results/            committed eval outputs, e.g. baseline-v1 test predictions + judgments
tests/              pytest suite
docs/plans/         roadmap and per-PR plans
```

Model code lives in `modeling/`, not `models/`, because `.gitignore` excludes `models/` (that name is reserved for weight files).
