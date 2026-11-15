# Baseline: Text → Mermaid with a Frozen Qwen3 Encoder and a Transformer Decoder

## Context
Deep-Mermaid needs a simple, reasonably strong **baseline** that later, more complex experiments can be compared against. The task is to generate Mermaid code from a natural-language description, with **one model covering every diagram type** (flowchart, sequence, class, state, ER, gantt, …). The repo is currently empty apart from README, LICENSE and `.gitignore`, so everything below is new code.

Decisions already made:
- Encoder: **Qwen/Qwen3-Embedding-0.6B**, **frozen**
- Decoder: a **small Transformer decoder trained from scratch** that cross-attends to the encoder states
- Training: **plain PyTorch + 🤗 accelerate**. Compute is still TBD, and accelerate covers single-GPU, multi-GPU and mixed precision without code changes.
- Data: **config-driven HF dataset adapters**, because the datasets haven't been picked yet
- Eval: val loss/perplexity, Mermaid syntax-validity rate, BLEU/chrF/exact match, **type accuracy**, all broken down **per diagram type**. LLM-as-judge comes later.
- Decoder vocab: the **full Qwen vocab**, with no trimming or custom BPE
- Input: **text only**, with no diagram-type hint
- Best checkpoint chosen by **val loss**
- **Weights & Biases by default**: metrics go to a W&B run, and trained model checkpoints are uploaded as W&B model artifacts **under that same run**
- Environment: **pip + requirements.txt**
- Encoder input uses Qwen3-Embedding's instruct format: `"Instruct: Describe a Mermaid diagram to generate\nQuery:<text>"` (no space after `Query:`, matching the documented format)
- Encoder states for train/val are **computed once and cached** (the encoder is frozen), so training skips the encoder; generation and the test set encode on the fly. Originally on the fly; changed in 05-train.md
- Reported numbers use **temperature sampling, T=1.0** (configurable; greedy available as `temperature=0`)
- Data: **`Deep-Mermaid-SCJ/MermaidDatasetFixed`**, a cleaned copy of `Celiadraw/text-to-mermaid` in which every diagram parses and `diagram_type` is stored as a column (9,361 rows, `prompt`→`output`, train-only; see [scripts/clean_dataset/](../../scripts/clean_dataset/)). Originally `Celiadraw/text-to-mermaid` (9,748 rows). It gets a seeded 80/10/10 split stratified by type. `include_types` = flowchart, sequenceDiagram, classDiagram, erDiagram, stateDiagram, gantt, mindmap. Token limits are 128 source / 512 target (see 01-scaffolding.md for the dataset profile).
- Eval also reports **reference-code validity per type** as the best achievable score. It was 82.1% on the original dataset and is 100% after cleaning.

## Repo layout
```
configs/baseline.yaml            # model + train + data config (single source of truth)
deep_mermaid/
  __init__.py
  config.py                      # dataclasses + YAML loading
  data/
    registry.py                  # dataset adapter specs → normalized {text, code, diagram_type}
    preprocess.py                # strip ``` fences, normalize whitespace, infer diagram_type, filter/dedupe
    dataset.py                   # tokenization + torch Dataset
    collate.py                   # dynamic padding, masks, labels
  modeling/                      # NOTE: not "models/" — .gitignore ignores models/
    encoder.py                   # frozen Qwen3-Embedding wrapper
    decoder.py                   # Transformer decoder
    seq2seq.py                   # ties them together; forward() + generate()
  eval/
    metrics.py                   # BLEU/chrF/EM via sacrebleu, per-type aggregation
    mermaid_validity.py          # Python wrapper around the Node validator
scripts/
  train.py                       # accelerate training loop
  evaluate.py                    # generate on a split → metrics JSON + predictions JSONL
  inspect_data.py                # print stats/samples for configured datasets
tools/mermaid_validator/         # package.json + validate.mjs (mermaid.parse in batch)
tests/                           # small pytest checks (see Verification)
requirements.txt
```

## Data pipeline
- **Adapter config** (in `baseline.yaml`): one entry per dataset:
  ```yaml
  datasets:
    - name: <hf_repo_id>
      config: null
      splits: {train: train, val: validation, test: test}   # missing → seeded random split
      text_field: description
      code_field: mermaid_code
      type_field: null          # null → infer from code
      weight: 1.0               # optional up/down-sampling
  ```
- `registry.py` loads each dataset with `datasets.load_dataset`, maps it to `{text, code, diagram_type, source}`, then concatenates the splits across datasets.
- `preprocess.py`:
  - strips markdown ```` ```mermaid ```` fences and `%%{init}%%` blocks (optional flag)
  - normalizes line endings
  - infers `diagram_type` from the code's first keyword (`flowchart|graph`, `sequenceDiagram`, `classDiagram`, `stateDiagram(-v2)`, `erDiagram`, `gantt`, `pie`, `mindmap`, `journey`, `gitGraph`, … else `other`)
  - drops empty or overlong pairs
  - removes exact duplicates on `(text, code)`. There's no cross-split leakage check; we trust the dataset for now.
- Tokenization: one **Qwen tokenizer** for both sides, so no new vocab is needed. Source gets max ~512 tokens, right-padded. Target is `code + <eos>`, max ~1024 tokens, with a BOS/start token prepended for teacher forcing.
- Collate: dynamic padding per batch. Labels are padded with `-100`. Returns `src_ids, src_mask, tgt_in, labels`.
- No diagram-type conditioning token is needed, because the type keyword is the first thing the decoder generates.

**Multi-type coverage**: a single model learns all types together, and there is no fixed list of types it can produce.
- Preprocessing **keeps indentation**, which `mindmap` and `gantt` sections depend on. It only normalizes line endings and trailing spaces.
- Targets longer than `max_tgt_len` are **dropped, not truncated**, so the model never learns to stop partway through a diagram. `inspect_data.py` reports length by type so the limit can be tuned.
- Optional **diagram-type filter** (`data: {include_types: null, exclude_types: []}`) is applied after type inference, so rare types can be dropped later just by changing config. No resampling is done.
- The validator pins a recent `mermaid` version, so newer types (`block-beta`, `architecture-beta`, `xychart-beta`, …) parse.

## Model
- **Encoder** (`encoder.py`): `AutoModel.from_pretrained("Qwen/Qwen3-Embedding-0.6B")` with `requires_grad_(False)`, run in `eval()` mode under `torch.no_grad()` in bf16. Uses the full `last_hidden_state` (B, S, 1024), not the pooled embedding, so cross-attention can see every token.
- **Bridge**: `Linear(1024 → d_model)` + LayerNorm (trainable)
- **Decoder** (`decoder.py`): pre-norm `nn.TransformerDecoder` with:
  - `d_model=512`, 6 layers, 8 heads, `ff=2048`, dropout 0.1
  - learned positional embeddings (max 1024)
  - causal mask + memory key padding mask
  - **tied** input/output embeddings over the Qwen vocab (~151k × 512 ≈ 78M params, the largest decoder component)

  All of this is set from config so it can be scaled up later.
- **Loss**: cross-entropy over real target positions only. Label smoothing defaults to **0.0**, because smoothing combined with T=1.0 sampling would inject random tokens (see 03-model.md).
- **generate()**: temperature sampling (`temperature=1.0`, optional `top_p`), with `temperature=0` meaning greedy, plus `max_new_tokens`. Generation uses a fixed RNG seed so eval runs can be reproduced. `n_samples` (default 1) lets eval average metrics over several samples to reduce sampling noise. No KV cache for v1; it can be added if eval turns out to be slow.
- **Small-data regularization** (~7.8k train pairs, decoder trained from scratch): dropout 0.1–0.2, weight decay, keeping the best checkpoint by val loss (no early stopping; every run completes its schedule, see 05-train.md), and decoder size set from config so it can be shrunk to 4 layers × 384 if it overfits.

## Training loop (`scripts/train.py`)
- Uses `Accelerator(mixed_precision="bf16", gradient_accumulation_steps=…)`.
- Optimizer: AdamW (lr 3e-4, wd 0.01, betas 0.9/0.98) over **trainable params only**, with linear warmup (~1k steps) followed by cosine decay. Gradient clipping at 1.0.
- Evaluates val loss/perplexity every N steps. Every M steps it also runs a small generation sample (~200 val examples) for BLEU and validity. The checkpoint with the best val loss is saved. Checkpoints contain the decoder, bridge and optimizer state, but **not the frozen encoder**.
- **Logging: W&B by default** (`train.log_with="wandb"`) through accelerate's tracker. The resolved config is the run config. Train loss, lr, grad norm, val loss/ppl and the gen-eval metrics (BLEU/chrF/validity/type accuracy, overall and per type) are logged by step. A small `wandb.Table` of sample generations is logged at each gen eval. `log_with="tensorboard"` or `"none"` remain available for offline debugging.
- **Model checkpoints go to W&B under the same run.** On each new best val loss, the checkpoint dir is uploaded with `run.log_artifact(...)` as artifact `model-<run_id>` (type `model`) with aliases `best` + `step-<N>`; the final checkpoint gets `latest`. W&B deduplicates files, so repeated uploads only add what changed.
  - **Artifact contents:** decoder + bridge weights (`safetensors`), the resolved config, and `meta.json` (encoder name, tokenizer name, step, val loss, W&B run id).
  - **Not uploaded:** the frozen encoder, which is re-downloaded from HF by name, and the optimizer state.
  - Full checkpoints including optimizer state stay on local disk under `output_dir` for resuming.
- `evaluate.py --ckpt` accepts a local path or a W&B artifact ref (`<entity>/<project>/model-<run_id>:best`). It resumes the **training run** (`wandb.init(id=<run_id>, resume="must")`) and logs test metrics under `test/*`, plus the predictions table, so training, model and test results all live in one run.
- Seeds are fixed. Setup: `wandb login` once (or `WANDB_API_KEY`). `WANDB_MODE=offline` works without network access, and runs sync later.
- Compute-agnostic knobs: `batch_size`, `grad_accum`, `max_src_len`, `max_tgt_len` and `gradient_checkpointing` all live in config.

## Evaluation (`scripts/evaluate.py`)
- Generates for the val or test split and writes `predictions.jsonl` with `{text, ref, pred, diagram_type, source}`. Keeping all fields means LLM-as-judge can reuse the file later.
- Metrics reported overall and **per diagram type**:
  - test loss/perplexity
  - corpus BLEU and chrF (sacrebleu)
  - exact match on whitespace-normalized code
  - **syntax validity rate**
  - **type accuracy**: the canonical type of the prediction's first keyword (same inference as preprocessing) matches the reference type. This separates choosing the wrong diagram type from writing bad code for the right type. Also reported as a reference-type × predicted-type confusion table.
- Syntax validity: `tools/mermaid_validator/validate.mjs` reads JSONL from stdin, calls `mermaid.parse()` on each item (with jsdom/DOMPurify shims if needed), and writes `{id, valid, error}` to stdout. The Python wrapper calls it once per batch, which is far faster than spawning `mmdc` per sample. Requires Node ≥18 and `npm install` in that folder.
- Output: `metrics.json` plus a printed per-type table.

## Dependencies (`requirements.txt`)
`torch`, `transformers>=4.51` (Qwen3 support), `accelerate`, `datasets`, `sacrebleu`, `pyyaml`, `wandb`, `tensorboard`, `pytest`. The validator also needs Node.js with `mermaid` and `jsdom`.

## Verification
1. `pytest tests/` covers:
   - preprocess: fence stripping and diagram-type inference on fixed examples
   - collate: shapes, `-100` padding and mask alignment
   - model: forward pass on a tiny batch gives a finite loss, and causal-mask correctness (changing a future token doesn't change earlier logits)
   - validator: one valid and one invalid Mermaid snippet
2. `python scripts/inspect_data.py --config configs/baseline.yaml` shows dataset sizes, per-type counts, length histograms and a few samples.
3. **Overfit test**: `accelerate launch scripts/train.py --config configs/baseline.yaml --overfit 32`. Train loss should go to ~0, and greedy generation should reproduce the 32 targets (EM ≈ 100%, validity ≈ 100%). This is the key end-to-end check.
4. A short real run (a few thousand steps) should show val loss decreasing and validity/BLEU going up from step 0.
5. `python scripts/evaluate.py --ckpt <best> --split test` writes `metrics.json` with per-type numbers, which is the baseline to record.

## PR breakdown
Claude implements the PRs in order. Each branch comes off `main` (`baseline/0N-<name>`), and the next PR starts once its dependencies are merged. PRs 2, 3 and 4 depend only on PR 1, so they can be opened together.

**Plan-review gate for every PR**: the user reviews each plan before its code is written.
1. Create branch `baseline/0N-<name>` from up-to-date `main`.
2. Write `docs/plans/0N-<name>.md` and commit it as the branch's first commit. Sections: **Goal**, **Scope (in/out)**, **Files**, **Interfaces consumed/provided**, **Tests**, **Acceptance criteria**, **Review checklist**. The plan reflects what earlier PRs actually merged, not only this master plan.
3. **Stop and ask the user to review the plan.** Apply any edits, then wait for an explicit go-ahead.
4. Implement, run tests, push, and open the PR. The PR description links to the plan, and the plan file merges with the code.
5. Once the PR is merged, move on to the next PR's step 1.

PR 1 gets the same gate. This master plan is only the overall roadmap; each PR's details are settled in its own plan.

| PR | Branch | Contents | Depends on | Acceptance |
|---|---|---|---|---|
| 1 | `baseline/01-scaffolding` | `requirements.txt`, package skeleton, `config.py` + `configs/baseline.yaml`, pytest setup, **batch contract** in `deep_mermaid/contracts.py` (`Example` = {text, code, diagram_type, source}; `Batch` = {src_ids, src_mask, tgt_in, labels, diagram_type}) | — | `pip install -r requirements.txt` works; config loads; empty test suite passes |
| 2 | `baseline/02-data` | registry, preprocess (fences, type inference, type filter, length drop, dedupe/leak check), stratified split, dataset + collate, `inspect_data.py` | 1 | unit tests pass; `inspect_data.py` prints stats for the chosen dataset |
| 3 | `baseline/03-model` | frozen encoder + instruct prefix, bridge, decoder, seq2seq loss, `generate()` (temperature/greedy, seeded) | 1 | forward gives a finite loss; causal-mask test; encoder has 0 trainable params |
| 4 | `baseline/04-eval-tools` | Node validator (pinned mermaid), Python wrapper, BLEU/chrF/EM, type accuracy + confusion table, per-type aggregation | 1 | valid/invalid snippets classified correctly; metric tests on fixtures |
| 5 | `baseline/05-train` | `train.py` (accelerate, AdamW + warmup/cosine, eval, best-ckpt by val loss (no early stopping), W&B logging + model artifacts in the same run) | 2, 3 | `--overfit 32` drives loss to ~0 and reproduces the targets |
| 6 | `baseline/06-evaluate` | `evaluate.py` → `predictions.jsonl` + `metrics.json` + per-type table; README "Baseline results" section | 4, 5 | test-split metrics recorded for the trained baseline |

Commits and PR bodies use the attribution lines from the session config.

## Open items (don't block implementation)
- The final HF dataset list. Adding one is a config entry; a new schema may also need a field mapping.
- Compute target, which only changes config values.
