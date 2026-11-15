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

To train without W&B, pass `train.log_with=tensorboard` or `train.log_with=none`. You can also set `WANDB_MODE=offline` and sync the runs later.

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
scripts/            train / evaluate / inspect / judge entry points (PRs 2, 4, 5, 6)
tools/              mermaid_validator (Node, pinned mermaid)    (PR 4)
tests/              pytest suite
docs/plans/         roadmap and per-PR plans
```

Model code lives in `modeling/`, not `models/`, because `.gitignore` excludes `models/` (that name is reserved for weight files).
