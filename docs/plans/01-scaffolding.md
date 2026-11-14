# PR 1: Scaffolding

Branch: `baseline/01-scaffolding` · Depends on: — · Roadmap: [00-roadmap.md](00-roadmap.md)

## Goal
Set up the project skeleton, the dependencies and the config system, and define the **data contract** shared by PRs 2–6. With these in place, the data, model and eval PRs can be built independently against fixed interfaces.

## Scope
**In**
- `requirements.txt` with pinned minimum versions
- Package skeleton `deep_mermaid/` with empty subpackages `data/`, `modeling/`, `eval/`
- `deep_mermaid/config.py`: typed dataclasses + YAML loader + CLI dot-overrides
- `configs/baseline.yaml` containing every setting from the roadmap, with the dataset entry left as a placeholder
- `deep_mermaid/contracts.py`: the `Example` and `Batch` contracts
- `deep_mermaid/utils.py`: `set_seed()`
- pytest setup (`pytest.ini`, `tests/test_config.py`, `tests/test_contracts.py`)
- README: setup instructions + repo layout

**Out**
- Any data loading, model or training code (PRs 2–5)
- The Node validator (PR 4)

## Files
```
requirements.txt
pytest.ini
configs/baseline.yaml
deep_mermaid/__init__.py
deep_mermaid/config.py
deep_mermaid/contracts.py
deep_mermaid/utils.py
deep_mermaid/data/__init__.py
deep_mermaid/modeling/__init__.py
deep_mermaid/eval/__init__.py
scripts/.gitkeep
tests/__init__.py
tests/test_config.py
tests/test_contracts.py
README.md                     (updated)
docs/plans/00-roadmap.md      (master plan, for reference)
docs/plans/01-scaffolding.md  (this file)
```

## Interfaces provided

### `requirements.txt`
```
torch>=2.3
transformers>=4.51      # Qwen3 support
accelerate>=0.33
datasets>=2.20
sacrebleu>=2.4
pyyaml>=6.0
wandb>=0.17
tensorboard>=2.16     # fallback logger
pytest>=8.0
```

### Config (`deep_mermaid/config.py`)
Nested dataclasses: `Config(data, model, train, generation, eval, wandb, seed, output_dir)`.

| Section | Key fields (defaults) |
|---|---|
| `DatasetSpec` | `name`, `config=None`, `splits={train,val,test}` (values may be `None` → auto split), `text_field`, `code_field`, `type_field=None` |
| `DataConfig` | `datasets: list[DatasetSpec]`, `split_ratios=(0.8,0.1,0.1)`, `max_src_len=128`, `max_tgt_len=512`, `include_types=None`, `exclude_types=[]`, `strip_init_directives=False`, `instruct_prefix="Instruct: Describe a Mermaid diagram to generate\nQuery: "` |
| `ModelConfig` | `encoder_name="Qwen/Qwen3-Embedding-0.6B"`, `freeze_encoder=True`, `d_model=512`, `n_layers=6`, `n_heads=8`, `d_ff=2048`, `dropout=0.1`, `max_tgt_positions=512`, `tie_embeddings=True` |
| `TrainConfig` | `batch_size=16`, `grad_accum=1`, `lr=3e-4`, `weight_decay=0.01`, `betas=(0.9,0.98)`, `warmup_steps=1000`, `max_steps=20000`, `grad_clip=1.0`, `label_smoothing=0.1`, `mixed_precision="bf16"`, `eval_every=500`, `gen_eval_every=2000`, `gen_eval_samples=200`, `early_stopping_patience=5`, `gradient_checkpointing=False`, `log_with="wandb"` (`"tensorboard"`/`"none"` also allowed) |
| `WandbConfig` | `project="deep-mermaid"`, `entity=None` (your default entity; set to the team entity to share runs), `run_name=None` (auto), `tags=["baseline"]`, `log_model=True` (upload checkpoints as artifacts in the same run), `log_model_aliases=["best","latest"]` |
| `GenerationConfig` | `temperature=1.0` (0 → greedy), `top_p=None`, `max_new_tokens=512`, `n_samples=1`, `seed=0` |

### Dataset: `Celiadraw/text-to-mermaid`
Profiled on 2026-11-14:
- **Size and splits:** 9,748 rows, `train` split only, columns `prompt` / `output`
- **Duplicates:** none
- **Length:** prompts ≤ 356 chars, outputs ≤ ~1.4k chars, hence the 128/512 token limits (PR 2 confirms them with the real tokenizer)
- **Type mix:** `graph` ≈ 55%, then sequence, class, ER, state, gantt and mindmap. About 300 rows use types that don't exist in Mermaid (`usecase`, `componentDiagram`, …), and those are excluded by default.

`configs/baseline.yaml`:
```yaml
data:
  datasets:
    - name: Celiadraw/text-to-mermaid
      config: null
      splits: {train: train, val: null, test: null}   # null → seeded stratified 80/10/10 from train
      text_field: prompt
      code_field: output
      type_field: null                                # inferred from code (PR 2)
  include_types: [flowchart, sequenceDiagram, classDiagram, erDiagram, stateDiagram, gantt, mindmap]
  exclude_types: []
```

**Canonical type names**, which `include_types` uses and PR 2's inference produces:
- skip leading `%%` comment lines
- strip trailing `;`
- `graph`/`flowchart` → `flowchart`
- `stateDiagram`/`stateDiagram-v2` → `stateDiagram`
- other real types keep their keyword
- anything unrecognized becomes `other:<keyword>`, so `inspect_data.py` still reports it

The API:
- `load_config(path: str, overrides: list[str] = []) -> Config`, with overrides like `train.lr=1e-4` or `model.n_layers=4`
- `config_to_dict(cfg) -> dict`, used to save the resolved config next to checkpoints
- Unknown keys raise an error, so typos are caught.

### Data contract (`deep_mermaid/contracts.py`)
```python
class Example(TypedDict):        # output of PR 2 preprocessing; input to PR 6 eval
    text: str
    code: str
    diagram_type: str            # e.g. "flowchart", "sequenceDiagram", "other"
    source: str                  # HF dataset name

@dataclass
class Batch:                     # output of PR 2 collate; input to PR 3 model / PR 5 train
    src_ids: LongTensor          # (B, S) right-padded with tokenizer pad id
    src_mask: LongTensor         # (B, S) 1 = real token, 0 = pad
    tgt_in: LongTensor           # (B, T) [BOS] + code tokens, padded with pad id
    labels: LongTensor           # (B, T) code tokens + [EOS], padded with -100
    diagram_type: list[str]      # (B,)
    def to(self, device) -> "Batch": ...

IGNORE_INDEX = -100
```
Shapes are fixed: `tgt_in[:, t]` predicts `labels[:, t]`.

## Tests
- `test_config.py`:
  - `baseline.yaml` loads into a `Config`
  - overrides are applied and type-cast (`train.lr=1e-4` → float)
  - an unknown key raises an error
  - `config_to_dict` round-trips
- `test_contracts.py`: `Batch.to("cpu")` keeps every field, and a hand-built batch passes a shape-consistency check helper (`Batch.validate()`)

## Acceptance criteria
- `pip install -r requirements.txt` succeeds in a fresh Python 3.10+ venv.
- `pytest` passes.
- `python -c "from deep_mermaid.config import load_config; print(load_config('configs/baseline.yaml'))"` works.

## Review checklist
- [ ] Config defaults match the roadmap decisions
- [ ] The `Batch` contract is sufficient for model, train and eval, with nothing missing
- [ ] Nothing ignored by `.gitignore` hides package code (we use `modeling/`, not `models/`)

## Notes for later PRs
- **Invalid references.** Some reference code is invalid Mermaid (e.g. 257 class diagrams use `Class X` instead of `class X`). PRs 4 and 6 report **reference validity per type** next to model validity, as the best achievable score.
- **Type accuracy.** PR 2's type inference (`infer_diagram_type(code) -> str`) must be a pure, reusable function, because PR 4 applies the same function to generated code to compute type accuracy and a reference × predicted type confusion table.
