# PR 5: Training

Branch: `baseline/05-train` · Depends on: PRs 1–4, the cleaned-dataset PR (merged), and **PR 5a (KV cache)** · Roadmap: [00-roadmap.md](00-roadmap.md)

## Goal
`scripts/train.py` trains the baseline end to end:
- an **accelerate** loop over the trainable parameters (bridge + decoder), with the frozen encoder's outputs **computed once and cached**, so training skips the encoder
- **val loss/perplexity** every `eval_every` steps, with the **best checkpoint chosen by val loss**. There is **no early stopping**: every run completes its full `max_steps` schedule.
- a periodic **generation check** on a fixed val subset, scored with PR 4's validator and metrics
- **W&B logging**, with the best model uploaded as an artifact in the same run
- `--overfit N`: an end-to-end sanity check

PR 6 then loads the best checkpoint for the test-set evaluation.

## Scope
**In**
- `deep_mermaid/training/`:
  - the training loop
  - val-loss and generation evaluation
  - the LR schedule
  - checkpoint save/load, including W&B artifact upload
  - the encoder-output cache (decision 12)
- `Batch` gets an optional `memory` field, and `MermaidSeq2Seq.forward()` uses it when present
- `scripts/train.py`: CLI with `--config`, overrides, `--overfit N` and `--resume DIR`
- Tests on the tiny model from PR 3, so CPU only with no downloads, plus a README "Training" section

**Out**
- Test-set evaluation, `predictions.jsonl`, the LLM judge, and loading a checkpoint from a W&B artifact reference (PR 6)
- The KV cache itself (PR 5a, merged first), multi-GPU testing, hyperparameter sweeps
- `train.gradient_checkpointing`: still ignored, as in PR 3. The frozen encoder stores no activations and the decoder is small.

## Facts this plan relies on
Measured on 2026-11-15 with the merged code and the cleaned dataset:
- **Data:** 7,478 / 934 / 934 examples. At `batch_size=16`, that's **468 steps per epoch**.
- **Target lengths in tokens:** median 61, p95 178, max 303.
- **Steps:** the configured `max_steps=20000` is about 43 epochs.
- **Compute: we'll train on a GPU.** For reference, the Mac (MPS) does about 1.4–2.3 s per training step at batch 16 (measured in PR 3), roughly 15 min per epoch, so the Mac is only for `--overfit` and debugging.
- **Mixed precision on MPS:** `Accelerator(mixed_precision="bf16")` is accepted but **silently runs fp32** (outputs stay `float32`). bf16 only takes effect on CUDA.
- **The encoder is about 30% of a training step.** On one real batch (16 × 54 source tokens, 16 × 282 target tokens, MPS), the encoder forward took **0.27 s of a 0.90 s step**. Its outputs never change: it's frozen, has no dropout and always gets the same inputs. Decision 12 caches them.
- **Generation on MPS, batch of 32:**
  - Without a KV cache: 64 new tokens took 7 s and 256 took 36 s, because every step re-runs the whole prefix. An untrained model rarely emits EOS, so at the 512-token cap, 200 samples would take about **15 minutes per generation check**.
  - PR 5a's KV cache makes it **2× faster at 64 tokens and 4.8× at 256**, with identical outputs. Decision 6 also caps the length.

## Design decisions to review
1. **Plain loop with accelerate.** No Trainer framework:
   - `accelerator.prepare(model, optimizer, train_loader, val_loader, scheduler)`
   - gradient accumulation through `accelerator.accumulate`
   - clipping with `accelerator.clip_grad_norm_` at `grad_clip=1.0`

   The same script runs on one GPU (the target), on MPS or on CPU. `accelerate launch` should also handle multi-GPU (DDP), but that isn't tested. The generation check runs on the main process only. On the GPU, `mixed_precision: bf16` takes effect (on MPS it's silently fp32).
2. **Optimizer and schedule.**
   - **Optimizer:** AdamW (lr 3e-4, betas 0.9/0.98, weight decay 0.01) over `requires_grad` parameters only. LayerNorm weights, biases and embeddings are excluded from weight decay (the standard split).
   - **Schedule:** a `LambdaLR` with linear warmup over `warmup_steps`, then cosine decay to 0 at `max_steps`.
3. **`max_steps` 20,000 → 10,000 (about 21 epochs), and it's the length of every run.** The cosine schedule decays the LR to 0 exactly at `max_steps`, and runs always finish, so the low-LR phase at the end always happens. 43 epochs is far more than a from-scratch decoder on 7.5k examples should need, and 21 still leaves room. `warmup_steps` stays 1,000 (about 2 epochs).
   - **How to tune it:** the first real run shows where val loss bottoms out. If that's well before 10k, the final baseline run uses a `max_steps` near that point, so the decay ends where the model is best. If val loss is still falling at 10k, raise it. Either way it's a config value, and later experiments reuse whatever the baseline used.
4. **Val loss is token-weighted.** Every val batch adds `loss × n_target_tokens` to a running sum, and the result is the sum divided by all target tokens. This matches the training loss definition, and isn't skewed by short diagrams in small batches. **Perplexity** = `exp(val_loss)`.
5. **Best checkpoint, no early stopping.**
   - Every `eval_every` (500) steps, plus once at the end: compute val loss. If it's a new best, save `best/`.
   - Overfitting late in a run doesn't hurt the result, because `best/` keeps the lowest-val-loss weights wherever they occurred. Early stopping would only have saved compute, and on a GPU that matters little. Running to the end also shows the full val-loss curve, which is what decision 3's tuning needs.
   - `train.early_stopping_patience` is **removed** from the config. Unknown keys raise an error, so an old override fails loudly instead of being silently ignored.
6. **Generation check** (every `gen_eval_every` = 2,000 steps, on the main process):
   - **Subset:** a **fixed** subset of `gen_eval_samples` (200) val examples, picked once at startup, proportional to type with at least 5 per type. The same examples every time, so the curves are comparable.
   - **Decoding:** uses `cfg.generation` (T=1.0, seeded generator, re-seeded at every check), so sampling noise doesn't change between checks.
   - **Length cap:** `max_new_tokens` = longest reference in the subset + 16 (about 320 instead of 512). With PR 5a's KV cache, the check is quick on the GPU. The cap is a cheap safety net against an early model that never emits EOS.
   - **Encoder:** the check calls `generate()`, which runs the real encoder on its 200 prompts (cheap), rather than the cache. So it exercises exactly the path PR 6 uses.
   - **Scoring:** predictions are decoded (`skip_special_tokens`) and passed through `normalize_code`, like the references. Then `validate_mermaid` and `compute_metrics` (PR 4) produce validity, type accuracy, BLEU, chrF and EM, overall and per type.
   - **Without Node:** if the validator can't run, the check logs a warning and skips validity only. Training never crashes because of the validator.
   - **Samples:** each check also logs a table of 10 sample generations (prompt, reference, prediction, valid).
7. **Checkpoints on disk** (`output_dir/<run_name>/`):
   - **`best/`:**
     - `model.safetensors` (bridge + decoder, `trainable_state_dict()` from PR 3, about 415 MB in fp32)
     - `config.yaml` (the resolved config)
     - `meta.json` (step, val loss, encoder and tokenizer names, W&B run id)
     - This is everything PR 6 needs to rebuild the model.
   - **`last/`:** `accelerator.save_state()`, holding the model, optimizer, scheduler, RNG states and step. It's overwritten at each eval. `--resume <run dir>` continues from it.
8. **Proposed: upload to W&B once, at the end of training**, rather than on every new best as the roadmap said.
   - **Why:** each upload is about 415 MB, the weights change completely each time so W&B can't deduplicate them, and a run may improve 10+ times.
   - **What gets uploaded:** the artifact `model-<run_id>` with aliases `best` and `step-<N>`, uploaded from a `finally:` block so it also happens after Ctrl-C or a crash inside the loop.
   - **If the process is killed outright:** the checkpoint is still in `best/` on disk, and `scripts/train.py --upload-only <run dir>` uploads it later.
   - Optimizer state is never uploaded.
9. **Logging.**
   - **Setup:** accelerate trackers (`log_with`: wandb | tensorboard | none). The resolved config is the run config, and `wandb.entity`, `run_name` and `tags` come from the config.
   - **Logged by step:**
     - `train/loss`, `train/lr`, `train/grad_norm` every 50 steps
     - `val/loss`, `val/ppl`, `val/best_loss` at every eval
     - `gen/<metric>` and `gen/<type>/<metric>` at every generation check
   - **Console:** the same numbers, plus the per-type table from `format_table`.
10. **`--overfit N`, the end-to-end check.** It trains on the first N train examples (stratified) and evaluates on the same N, with dropout 0 and `temperature=0` for the generation check, and `max_steps=1000`, `warmup_steps=50`, `eval_every=100`, `gen_eval_every=500`. W&B logs to the `overfit` tag. Pass: train loss < 0.05, and greedy generation reproduces at least 95% of the N targets exactly, all of them valid. The defaults are N=32, which takes a few minutes on the GPU or about 30 minutes on MPS.
11. **Seeds:** `set_seed(cfg.seed)` at startup, the seeded train-loader generator (PR 2), and the generation seed (decision 6). The same config should give the same run on the same hardware. GPU kernels may cause small differences.

12. **Encoder-output cache** (`train.cache_encoder: true`). This reverses the roadmap's original "compute on the fly" decision.
    - **What's cached:** at startup, the frozen encoder runs once over every **train and val** source (about 8.4k examples). Each example's hidden states are stored **unpadded**, as (S_i × 1024), in the encoder's own output dtype: bf16 on the GPU, so they're stored losslessly, and fp32 on CPU/MPS.
    - **Size:** about 0.85 GB in bf16, in CPU RAM. It's also saved to `train.encoder_cache_dir` so later runs skip the computation, which takes about 1–2 minutes on the GPU.
    - **How it's used:**
      - The dataset returns each example's cached states. The `Collator` pads them into `Batch.memory` (B × S × 1024), with the same `src_mask`.
      - `forward()` does `bridge(batch.memory)` instead of `bridge(encoder(src_ids))`. The bridge and decoder are trained exactly as before.
    - **Invalidation:** the cache file name is a hash of the encoder name, the dtype, the tokenizer, `instruct_prefix`, `max_src_len` and all source token ids. Any change to the data, the prompt format or the encoder produces a new file automatically, so a stale cache can't be used by mistake.
    - **Not cached:** the test split, because PR 6 encodes on the fly, and the generation check (decision 6).
    - **Turning it off:** `train.cache_encoder: false` restores on-the-fly encoding. That's also the reference in the tests.
    - **Speedup:** about 30% per step if the GPU split matches MPS. The first real run measures it.

## Config changes
```yaml
train:
  max_steps: 10000          # was 20000; every run trains this long (decision 3)
  # early_stopping_patience: removed (decision 5)
  log_every: 50             # new: train/* logging interval
  cache_encoder: true       # new: encode train/val sources once, train from the cache (decision 12)
  encoder_cache_dir: outputs/encoder_cache   # new
wandb:
  log_model: true           # now means "upload best/ at the end of the run" (decision 8)
  log_model_aliases: [best] # step-<N> is added automatically
```
Everything else in `train:` already exists and is used as-is. `gen_eval_samples` and the `generation:` section are unchanged.

## Files
```
deep_mermaid/training/__init__.py     exports
deep_mermaid/training/schedule.py     warmup_cosine(step, warmup, max_steps) -> lr multiplier
deep_mermaid/training/evaluation.py   val_loss(), pick_gen_subset(), gen_eval()
deep_mermaid/training/checkpoint.py   save_best(), load_best(), upload_artifact()
deep_mermaid/training/encoder_cache.py  build_or_load(), CachedDataset (adds "memory" to each item)
deep_mermaid/training/loop.py         TrainResult, train()
deep_mermaid/contracts.py             (Batch.memory: optional (B, S, H) encoder states)
deep_mermaid/data/collate.py          (pads "memory" when items have it)
deep_mermaid/modeling/seq2seq.py      (forward() uses batch.memory when present)
scripts/train.py                      CLI: --config, overrides, --overfit N, --resume DIR, --upload-only DIR
deep_mermaid/config.py, configs/baseline.yaml   (max_steps, log_every, log_model_aliases)
tests/test_training.py
README.md                             (+ Training section)
```

## Interfaces provided
```python
# schedule.py
def warmup_cosine(step: int, warmup: int, max_steps: int) -> float      # 0 -> 1 linear, then cosine -> 0

# evaluation.py
def val_loss(model, loader, accelerator) -> dict        # {"loss", "ppl", "n_tokens"}, token-weighted
def pick_gen_subset(examples, n: int, seed: int) -> list[int]           # indices, stratified by type
def gen_eval(model, dataset, idx, tokenizer, gen_cfg, *, temperature=None, validator_dir=...) -> tuple[dict, list[dict]]
    # (compute_metrics() output, sample rows for the table)

# checkpoint.py
def save_best(model, cfg, path, meta: dict) -> None      # model.safetensors + config.yaml + meta.json
def load_best(path, tokenizer=None, device=None) -> tuple[MermaidSeq2Seq, Config, dict]   # used by PR 6
def upload_artifact(run, path, aliases: list[str]) -> None

# encoder_cache.py
def cache_key(cfg, examples_src_ids) -> str                              # hash -> file name
def build_or_load(encoder, datasets: dict, cfg, device) -> dict[str, list[Tensor]]   # split -> per-example (S_i, H)
class CachedDataset(Dataset):                                            # wraps MermaidDataset; item["memory"]

# loop.py
@dataclass
class TrainResult:
    best_dir: Path; best_val_loss: float; best_step: int; last_step: int; run_id: str | None

def train(cfg, model, tokenizer, loaders, *, run_dir, resume=False, overfit=False) -> TrainResult
```
`train()` takes the model and dataloaders as arguments, so the tests can pass in the tiny model and fake data. `scripts/train.py` builds the real ones.

## Tests (`tests/test_training.py`, CPU, a few seconds)
They use the tiny model and fake tokenizer from `conftest.py`, with fake rows through `build_datasets(row_loader=...)` and `log_with=none`.
- **Schedule:** 0 at step 0, 1 at the end of warmup, 0.5 halfway through the decay, 0 at `max_steps`.
- **Val loss:** equals a reference computed by summing token-level cross-entropy over the whole val set. Batch size doesn't change it.
- **The loop:** a short run lowers train loss. Encoder weights stay byte-identical.
  - `best/` is written with the expected files, and `load_best()` rebuilds a model with identical logits.
- **No early stopping:** with a validation set the model can't improve on, the run still reaches `max_steps`, and `best/` holds the step with the lowest val loss.
- **Encoder cache:**
  - Training with `cache_encoder=true` gives the **same loss and gradients** as with `false` (fp32, tiny model, atol 1e-6).
  - The cache file is reused on a second run, and changing `instruct_prefix` or one source example produces a different key.
  - Padded `memory` in a batch matches `src_mask`.
- **Resume:** run 20 steps, then resume to 40. The step count, scheduler LR and best val loss continue, rather than restarting.
- **Generation check:**
  - the subset is stratified and deterministic
  - the metrics dict has the `compute_metrics` keys
  - without a validator, `validity` is missing and nothing crashes
- **Overfit:** the tiny model memorizes 8 examples, and greedy generation reproduces them. This is the same idea as PR 3's test, but through `train()`.
- **Artifact upload:** a fake run object records `log_artifact` calls; the upload happens once, with `best` and `step-N` aliases, including after an exception inside the loop.

## Acceptance criteria
- `pytest` passes.
- On the real model, `python scripts/train.py --overfit 32` reaches train loss < 0.05, and greedy generation reproduces at least 95% of the 32 targets, all valid. The W&B run shows the curves and the artifact.
- A short real run (`train.max_steps=1500`) shows val loss falling, and a generation check with metrics for all 7 types.

## Open items
- **GPU details.** The model and type of GPU only change config values (`batch_size`, `grad_accum`, `mixed_precision`). Once it's known, the first real run gives the time per step, and with that the time for a full 10k-step run.
- **W&B team entity.** `wandb.entity: null` logs to each person's own account. Set it to the team's entity so runs are shared.

## Review checklist
- [ ] OK with no early stopping: every run trains for the full `max_steps`, and `best/` keeps the lowest val loss (decision 5)
- [ ] OK with `max_steps` 20,000 → 10,000, tuned after the first run (decision 3)
- [ ] OK with the generation check: 200 fixed val examples, T=1.0 with a fixed seed, length capped at the longest reference + 16 (decision 6)
- [ ] OK with uploading the best model to W&B once at the end, instead of on every improvement (decision 8)
- [ ] OK with the `--overfit 32` pass criteria (decision 10)
- [ ] OK with caching the frozen encoder's outputs for train/val, on by default, with automatic invalidation by hash (decision 12)
- [ ] Team W&B entity name, if runs should be shared
