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
  eval/             metrics, Mermaid syntax validation          (PR 4)
scripts/            train / evaluate / inspect entry points     (PRs 2, 5, 6)
tests/              pytest suite
docs/plans/         roadmap and per-PR plans
```

Model code lives in `modeling/`, not `models/`, because `.gitignore` excludes `models/` (that name is reserved for weight files).
